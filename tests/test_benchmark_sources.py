"""Independent mutations and paper-row spot checks for the 2026-12 benchmark index."""
from collections import Counter
from copy import deepcopy
import json
import unittest

from scripts.benchmark_evidence import FIELDS, SNAPSHOT, SOURCES, legacy_asr_points, observations


class BenchmarkSources(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.snapshot = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
        cls.ledger = json.loads(SOURCES.read_text(encoding="utf-8"))
        cls.rows = [dict(zip(FIELDS, r)) for r in observations(cls.snapshot)]

    def cell(self, name, key, path):
        row, = (r for r in self.rows if r["row"] == name and r["metric"] == key and path in r["pointer"])
        return row

    def test_coverage_and_versioned_locator(self):
        expected_reviewed = sum(len(t["rows"]) * len(t["metrics"]) for t in self.ledger["tables"])
        expected_sources = len({t["source"].split("#")[0] for t in self.ledger["tables"]})
        self.assertGreaterEqual(len(self.rows), 1200)
        self.assertEqual(len({r["pointer"] for r in self.rows}), len(self.rows))
        reviewed = [r for r in self.rows if r["checked_on"]]
        self.assertEqual(len(reviewed), expected_reviewed)
        self.assertGreaterEqual(expected_sources, 51)
        self.assertEqual(len({r["source"].split("#")[0] for r in reviewed}), expected_sources)
        self.assertEqual(len({r["pointer"].split("/")[2] for r in reviewed}), 7)
        self.assertTrue(all(r["locator"].count(" | ") == 2 for r in reviewed))
        counts = Counter(r["review"] for r in self.rows)
        self.assertLessEqual(
            set(counts),
            {"table_checked", "corrected_context", "corrected", "supplemented",
             "source_missing", "missing", "protocol_only"},
        )
        # 2026-12-25 snapshot incorporates all previously corrected/supplemented cells natively.
        self.assertEqual(counts["corrected"], 0)
        self.assertEqual(counts["supplemented"], 0)
        self.assertGreaterEqual(counts["source_missing"], 3)
        self.assertGreaterEqual(counts["corrected_context"], 35)
        self.assertEqual(
            counts["table_checked"] + counts["corrected_context"] + counts["source_missing"],
            expected_reviewed,
        )
        self.assertEqual(
            counts["missing"] + counts["protocol_only"],
            len(self.rows) - expected_reviewed,
        )

    def test_retain_printed_values_and_source_scope(self):
        # Rows in Qwen3-ASR Table 3, not the later ablation table (stale values must not regress).
        for model, stale, original in [
            ("Qwen3-ASR-1.7B", 3.91, 4.58),
            ("Qwen3-ASR-0.6B", 4.41, 6.00),
            ("Whisper-large-v3", 7.91, 4.87),
        ]:
            r = self.cell(model, "mls_en_wer", "multilingual_qwen3")
            self.assertEqual((r["review"], json.loads(r["value"]), json.loads(r["reviewed_value"])),
                             ("table_checked", original, original))
            self.assertNotEqual(json.loads(r["value"]), stale)
            self.assertIn("2601.21337v1#S4.T3", r["source"])
        # Sesame1B: the published overall score is distinct from the Emotions result.
        s = self.cell("Sesame CSM-1B", "emotions_pct", "emergent_tts")
        self.assertEqual((s["review"], s["value"], s["reviewed_value"]), ("table_checked", "7.32", "7.32"))
        t = self.cell("Sesame CSM-1B", "overall_pct", "emergent_tts")
        self.assertEqual((t["review"], t["value"], t["reviewed_value"]), ("table_checked", "15.96", "15.96"))
        f = self.cell("Fish Audio S2", "zh_wer_pct", "multilingual_tts")
        self.assertEqual(f["review"], "corrected_context")
        self.assertIn("CV3-Eval", f["locator"])
        g = self.cell("IBM Granite-Speech-5.0-470M-TurboCTC (Paper 7-set robust FT)",
                      "rtfx_h100_b128", "paper_7set")
        self.assertEqual((g["review"], g["reviewed_metric"], float(g["reviewed_value"])),
                         ("table_checked", "rtfx_h100_b128", 13715.0))
        self.assertIn("H100 batch 128", g["locator"])
        self.assertFalse(any(r["metric"] == "rtfx_h200" and "paper_7set" in r["pointer"] for r in self.rows))

    def test_june_seven_excludes_tedlium_and_cannot_supply_december_throughput(self):
        # Qwen3-ASR-1.7B-hf card, 26 June 2026, AMI through VoxPopuli — isolated from legacy 8-set entries.
        rates = [9.26, 9.88, 7.25, 1.24, 2.92, 2.58, 5.99]
        self.assertFalse(
            any(
                r["row"] == "Qwen3-ASR-1.7B" and "matrix_1_open_asr_leaderboard/entries/" in r["pointer"]
                for r in self.rows
            ),
            "June 7-set Qwen3-ASR-1.7B must not be mixed back into legacy 8-set entries",
        )
        june = self.cell("Qwen3-ASR-1.7B", "avg_wer_pct", "hf_2026_06_26_7set_no_tedlium/entries/")
        self.assertEqual(june["review"], "corrected_context")
        self.assertEqual(june["reviewed_metric"], "hf_2026_06_26_avg7_wer_pct")
        self.assertEqual(float(june["reviewed_value"]), round(sum(rates) / len(rates), 2))
        self.assertIn("without TED-LIUM", june["locator"])
        june_rtfx = self.cell("Qwen3-ASR-1.7B", "rtfx", "hf_2026_06_26_7set_no_tedlium/entries/")
        self.assertEqual((june_rtfx["review"], june_rtfx["value"]), ("missing", "null"))
        dec = self.cell("Qwen3-ASR-1.7B", "avg7_wer_pct", "urgent24")
        self.assertEqual(float(dec["reviewed_value"]), 5.75)
        self.assertNotEqual(june["source"], dec["source"])

    def test_legacy_comparison_requires_both_values_from_the_same_paper(self):
        # Open ASR v1 paper Table 3, exact pairs, including near-equal speeds.
        points = legacy_asr_points()
        self.assertEqual(points, legacy_asr_points(self.snapshot))
        self.assertEqual({p["label"]: (p["avg_wer_pct"], p["rtfx"]) for p in points}, {
            "NVIDIA Canary Qwen 2.5B": (5.63, 418.28),
            "IBM Granite Speech 3.3 8B": (5.74, 145.42),
            "NVIDIA Parakeet TDT 0.6B v2": (6.05, 3386.02),
            "Microsoft Phi 4 Multimodal Instruct": (6.02, 151.1),
            "NVIDIA Parakeet TDT 0.6B v3": (6.32, 3332.74),
            "OpenAI Whisper Large v3": (7.44, 145.51),
        })
        self.assertEqual({p["source"] for p in points}, {"https://arxiv.org/html/2510.06961v1"})
        self.assertFalse(any("Turbo" in p["label"] or p["model"].startswith("Qwen3-ASR") for p in points))
        changed = deepcopy(self.snapshot)
        changed["sota_matrices"]["matrix_1_open_asr_leaderboard"]["entries"][4]["rtfx"] = 151.1
        with self.assertRaisesRegex(ValueError, "Frozen cell changed"):
            legacy_asr_points(changed)

    def test_original_absence_distinct_from_snapshot_omission(self):
        api = self.cell("ElevenLabs Scribe v3 (API)", "rtfx_h200", "urgent24")
        self.assertEqual((api["review"], api["reviewed_value"]), ("source_missing", "null"))
        ultravox = self.cell("Ultravox v0.7", "turn_take_rate_pct", "bench_v3")
        self.assertEqual((ultravox["review"], float(ultravox["value"]), float(ultravox["reviewed_value"])),
                         ("table_checked", 96.0, 96.0))
        omitted = self.cell("Qwen3-ASR-1.7B", "rtfx", "hf_2026_06_26_7set_no_tedlium/entries/")
        self.assertEqual((omitted["review"], omitted["value"]), ("missing", "null"))
        changed = deepcopy(self.snapshot)
        table = changed["sota_matrices"]["matrix_1_open_asr_leaderboard"]
        table["revised_2026_9set_with_urgent24"]["entries"][-1]["rtfx_h200"] = 0
        with self.assertRaisesRegex(ValueError, "Frozen cell changed"):
            next(observations(changed))

    def test_reject_transposed_columns_lost_rows_and_unpinned_citations(self):
        for kind in ("swapped", "dropped", "version", "duplicate", "boolean"):
            with self.subTest(kind=kind):
                ledger = deepcopy(self.ledger)
                table = ledger["tables"][0]
                if kind == "swapped":
                    table["metrics"].reverse()
                elif kind == "dropped":
                    table["rows"][0]["values"].pop()
                elif kind == "version":
                    table["source"] = "https://arxiv.org/html/2510.06961"
                elif kind == "duplicate":
                    ledger["tables"].append(table)
                else:
                    table["rows"][0]["values"][0] = True
                with self.assertRaises(ValueError):
                    next(observations(self.snapshot, ledger=ledger))

    def test_reject_changed_budget_panel_concurrency_and_breakdown(self):
        for field in ("budget", "panel", "concurrency", "split"):
            with self.subTest(field=field):
                s = deepcopy(self.snapshot)
                table = s["sota_matrices"]["matrix_7_audiogen_v2a_music_sep"]["subtable_b_full_song_music"]
                table["wildsongbench_yue2_tab1_tab2"]["entries"][0][field] = "other"
                with self.assertRaisesRegex(ValueError, "configuration"):
                    next(observations(s))
        s = deepcopy(self.snapshot)
        table = s["sota_matrices"]["matrix_1_open_asr_leaderboard"]["same_harness_mandarin_4set_firered"]
        table["entries"][1]["breakdown"]["ws_net"] = 4.67
        with self.assertRaisesRegex(ValueError, "ws_net"):
            next(observations(s))
        s = deepcopy(self.snapshot)
        s["sota_matrices"]["matrix_5_full_duplex_and_voice_agent"]["protocol_8_elements"]["config"] = "other"
        with self.assertRaisesRegex(ValueError, "changed protocol"):
            next(observations(s))
