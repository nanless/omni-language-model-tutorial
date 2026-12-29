"""Mutation checks for claim scope, source identity and independent examples."""
from copy import deepcopy
from decimal import Decimal
import unittest

from scripts import review_evidence as evidence


class ClaimEvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = evidence.read_json("scripts/book_manifest.json")
        cls.docs = dict(evidence.documents(cls.manifest))
        cls.titles = evidence.read_json("reports/reference_titles.json")
        cls.ledger = evidence.read_json("reports/claim_readings.json")
        cls.repos = evidence.upstream_rows(
            evidence.read_json(evidence.CH00 / "SOURCES.lock.json"),
            evidence.read_json("reports/upstream_readings.json"),
        )
        cls.rows = {row["id"]: row for row in cls.ledger["claims"]}

    def check_one(self, row, docs=None):
        ledger = dict(recorded_on=self.ledger["recorded_on"], claims=[row])
        return evidence.claim_rows(ledger, docs or self.docs, self.titles, self.repos)[row["id"]]

    def test_source_version_and_score_must_match_a_unique_prose_line(self):
        row = deepcopy(self.rows["task-latency"])
        row.pop("edition", None)
        del row["text_sha256"]  # This fixture uses different wording from the actual chapter.
        english = "Source 2604.04847v1, GPT-Realtime 6.89 s"
        docs = {("ch15", lang): (f"{lang}.md", [english]) for lang in ("zh", "en")}
        self.assertEqual(self.check_one(row, docs)["locations"], ["zh.md:1", "en.md:1"])
        for change in ["16.89", "6.890", "-6.89", "−6.89"]:
            with self.subTest(change=change):
                docs["ch15", "en"] = ("en.md", [english.replace("6.89", change)])
                with self.assertRaisesRegex(ValueError, "cannot locate"):
                    self.check_one(row, docs)
        for lines, error in [
            ([english.replace("v1", "v2")], "conflicting version"),
            ([english] * 2, "ambiguous"),
            (["## References", english], "cannot locate"),
            (["~~~text", english, "~~~"], "cannot locate"),
        ]:
            with self.subTest(lines=lines):
                docs["ch15", "en"] = ("en.md", lines)
                with self.assertRaisesRegex(ValueError, error):
                    self.check_one(row, docs)

    def test_cited_passage_changes_require_review_even_when_terms_still_match(self):
        # Verify mutation detection on live v3 claims whose exact text_sha256 is sealed to active handbooks.
        for key, language, before, after in [
            ("mimi-window", "zh", "因果", "非因果"),
            ("mimi-order", "en", "causal", "non-causal"),
            ("encodec-segments", "en", "EnCodec", "EnCodecV2"),
            ("qwen-axes", "zh", "裁剪", "填充"),
            ("s3-mel", "zh", "补齐", "截断"),
            ("gander-generation", "zh", "分层", "平铺"),
            ("gander-fork", "en", "Cerebellum", "Forebrain"),
        ]:
            with self.subTest(claim=key):
                row = self.rows[key]
                self.assertNotEqual(row.get("edition"), "v1_archived")
                docs = self.docs.copy()
                anchor = (row["document"], language)
                path, body = docs[anchor]
                mutated = [line.replace(before, after) for line in body]
                self.assertNotEqual(mutated, body, f"{before!r} not found in {path}")
                docs[anchor] = (path, mutated)
                with self.assertRaisesRegex(ValueError, "review changed text|cannot locate"):
                    self.check_one(row, docs)
                docs[anchor] = (path, [""] + body)
                self.check_one(row, docs)

    def test_real_ledger_requires_both_digests(self):
        row = deepcopy(self.rows["gap-scope"])
        ledger = {**self.ledger, "claims": [row]}
        del row["text_sha256"]
        with self.assertRaisesRegex(ValueError, "missing bilingual"):
            evidence.claim_rows(ledger, self.docs, self.titles)

    def test_replacing_both_url_and_version_does_not_reuse_a_review(self):
        for key, new_reference in [
            ("aria-prefix", "2604.15804v2"),
            ("omni-audio", "2601.15621v1"),
        ]:
            row = deepcopy(self.rows[key])
            row["source"] = row["source"].replace(row["reference"], new_reference)
            row["reference"] = new_reference
            with self.subTest(claim=key), self.assertRaisesRegex(ValueError, "changed evidence"):
                self.check_one(row)
        promoted = {**self.rows["rt-cap"], "review": "source_read"}
        with self.assertRaisesRegex(ValueError, "changed evidence"):
            self.check_one(promoted)

    def test_pinned_code_cannot_move_or_drop_the_blob(self):
        row = self.rows["encodec-segments"]
        self.check_one(row)
        for replacement in [
            dict(upstream="C1-01"),
            dict(blob_sha="0" * 40),
            dict(blob_sha=None),
            dict(source=row["source"].replace("model.py", "unread.py")),
            dict(source=row["source"].replace("0e2d0aed", "11223344")),
            dict(source=row["source"].split("#")[0] + "#L122-L123"),
            dict(source=row["source"].split("#")[0] + "#L181-L122"),
        ]:
            with self.subTest(replacement=replacement), self.assertRaises(ValueError):
                self.check_one({**row, **replacement})

    def test_swapping_datasets_invalidates_identical_numbers(self):
        row = deepcopy(self.rows["asr-mandarin"])
        row.pop("edition", None)
        del row["text_sha256"]
        self.assertTrue(row["ordered"])
        correct = "AISHELL-2 2.71, SpeechIO 2.88"
        swapped = "AISHELL-2 2.88, SpeechIO 2.71"
        docs = {("ch15", "zh"): ("zh.md", [correct]), ("ch15", "en"): ("en.md", [swapped])}
        with self.assertRaisesRegex(ValueError, "en.md"):
            self.check_one(row, docs)

    def test_ten_turn_bill_from_each_turn_without_triangular_formula(self):
        def total(cached):
            # In millionths of a dollar. No previous text output is billed again.
            price = Decimal(0)
            for turn in range(10):
                reuse = cached and turn > 0
                price += 120 * 32 + 240 * 64 + 40 * 24
                price += 1000 * (Decimal("0.40") if reuse else 4)
                price += turn * 360 * (Decimal("0.40") if reuse else 32)
            return price / 1_000_000

        hit, miss = total(True), total(False)
        self.assertEqual(hit, Decimal("0.21568"))
        self.assertEqual(miss, Decimal("0.7600"))
        self.assertIn(str(hit / 5), self.rows["cache-price"]["same_line"])
        self.assertIn(f"{miss / 5:.4f}", self.rows["rt-miss"]["same_line"])
        self.assertIn(f"{miss / hit:.2f}", self.rows["rt-miss"]["same_line"])
        self.assertEqual(self.rows["rt-cap"]["review"], "pending")

    def test_repeat_reliability_averages_after_exponentiation(self):
        row = self.check_one(self.rows["tau-macro"])
        self.assertEqual(row["reference"], "2406.12045v1")
        p = [0, 1]
        macro = sum(x ** 4 for x in p) / len(p)
        self.assertEqual(macro, 1 / 2)
        self.assertNotEqual(macro, (sum(p) / len(p)) ** 4)
        self.assertIn("1/16", row["same_line"])

    def test_simulator_boundaries_in_submission_and_handbook(self):
        for key, simulator, label, expected in [
            ("tau-ava", "v1.1", "Ava Zero", "91.0%"),
            ("tau-phonic", "v1.1", "phonic-1.1", "89.9%"),
            ("tau-gpt", "v1.0", "gpt-live-1", "81.7%"),
            ("tau-livekit", "v1.0", "LiveKit", "31.2%"),
        ]:
            row = self.check_one(self.rows[key])
            self.assertEqual(row["submission"]["simulator"], simulator)
            self.assertEqual(row["same_line"], [label, expected, simulator])
            if row.get("edition") != "v1_archived":
                commit = row["source"].split("/blob/")[1].split("/")[0]
                for lang in ("zh", "en"):
                    line, = [s for s in self.docs["hb06", lang][1] if commit in s and "Ava Zero" in s]
                    sections = line.split("v1.0")
                    segment = sections[0] if simulator == "v1.1" else sections[1]
                    self.assertIn(expected, segment)
                    self.assertIn(label, segment)
            for field, replacement in [("simulator", "v1.9"), ("pass_1_pct", {"airline": 100})]:
                damaged = deepcopy(self.rows[key])
                damaged["submission"][field] = replacement
                with self.assertRaisesRegex(ValueError, "simulator|domain scores"):
                    self.check_one(damaged)

    def test_examples_cannot_be_mistaken_for_matched_measurements(self):
        for key in ("selection-s1", "selection-s2"):
            row = self.check_one(self.rows[key])
            self.assertEqual(row["review"], "exercise_assumption")
            self.assertIsNone(row["source"])
            with self.assertRaisesRegex(ValueError, "missing primary source"):
                self.check_one({**self.rows[key], "review": "source_read"})
        # In v3.0, the S1/S2 selection exercise (legacy E15-12) lives in ex33_benchmarks-tracks-3-5-cases.md as E33-02,
        # while evaluation red-line exercises live in ex31_eval-principles-anti-shortcuts.md.
        from pathlib import Path
        root = Path(__file__).resolve().parents[1]
        for folder, terms in [
            ("exercises", ("E33-02", "E15-12", "S1", "S2")),
            ("exercises_en", ("E33-02", "E15-12", "S1", "S2")),
        ]:
            self.assertTrue((root / folder / "ex31_eval-principles-anti-shortcuts.md").is_file())
            ex_text = (root / folder / "ex33_benchmarks-tracks-3-5-cases.md").read_text(encoding="utf-8")
            for term in terms:
                self.assertIn(term, ex_text)

    def test_two_sessions_and_later_rate_are_not_one_calibration_result(self):
        for key in ("card-calibration", "card-table"):
            row = self.check_one(self.rows[key])
            self.assertEqual(row["same_line"][-5:], ["30", "50", "1.4", "125,000", "31.6 WPM"])
            if row.get("edition") != "v1_archived":
                for lang, expected_order in [
                    ("zh", ["30", "50", "1.4", "125,000", "31.6 WPM"]),
                    ("en", ["50", "30", "125,000", "1.4", "31.6 WPM"]),
                ]:
                    loc = row["locations"][0 if lang == "zh" else 1]
                    line_no = int(loc.rsplit(":", 1)[1])
                    line = self.docs["ch20", lang][1][line_no - 1]
                    pos = 0
                    for token in expected_order:
                        pos = line.index(token, pos) + len(token)
        for key in ("gap-panel", "gap-publication"):
            self.assertTrue({"484", "7,500"} <= set(self.rows[key]["same_line"]))

    def test_other_sources_and_unassessed_records_remain_searchable(self):
        docs = {("appendix_b", "zh"): ("zh.md", [
            "### 21.2.5 精读", "1. 张某 (2026). 测试。", "2. 2502.15919v1",
            "### 21.2.6 后续", "依照 RFC 4733 和 GB 45438-2025。",
            "~~~python", "## References", "https://github.com/not/a/reference", "~~~",
            "[Card](https://www.nejm.org/doi/10.1056/NEJMoa2314132)", "2510.07978",
        ])}
        hits = evidence.index_references(docs, set())
        self.assertEqual(hits["2502.15919"][0]["context"], "reading_list")
        self.assertEqual(hits["2510.07978"][0]["context"], "body")
        example = deepcopy(self.rows["gap-panel"])
        example.update(review="pending", locations=["zh.md:3"])
        result = evidence.coverage(docs, hits, {"gap-panel": example})
        self.assertEqual(result["counts"]["titles_with_source_read_claims"], 0)
        self.assertEqual(result["papers"]["2510.07978"]["claim_ids"], [])
        self.assertEqual(result["claim_status"]["gap-panel"], "pending")
        self.assertEqual(result["counts"]["locations_by_kind"], {
            "reading_without_arxiv": 1, "external_link": 1, "standard": 1,
        })
        self.assertEqual(result["other_locations"][1]["standards"], ["GB 45438-2025", "RFC 4733"])
        self.assertEqual(result["other_locations"][2]["location"], "zh.md:10")

    def test_unchanged_title_list_does_not_hide_loss_of_one_language(self):
        docs = {("ch11", "zh"): ("zh.md", ["2502.15919"]),
                ("ch11", "en"): ("en.md", ["2502.15919v1"])}
        titles = {"2502.15919": "Example"}
        evidence.check_title_index(evidence.index_references(docs, set()), titles)
        docs["ch11", "zh"] = ("zh.md", ["Example"])
        with self.assertRaisesRegex(ValueError, "one-sided"):
            evidence.check_title_index(evidence.index_references(docs, set()), titles)
