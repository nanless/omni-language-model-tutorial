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
        self.assertEqual(len(self.rows), 1154)
        self.assertEqual(len({r["pointer"] for r in self.rows}), 1154)
        reviewed = [r for r in self.rows if r["checked_on"]]
        self.assertEqual(len(reviewed), 794)
        self.assertEqual(len({r["source"].split("#")[0] for r in reviewed}), 51)
        self.assertEqual(len({r["pointer"].split("/")[2] for r in reviewed}), 7)
        self.assertTrue(all(r["locator"].count(" | ") == 2 for r in reviewed))
        self.assertEqual(Counter(r["review"] for r in self.rows), {
            "table_checked": 722, "corrected_context": 40, "corrected": 11, "supplemented": 18,
            "source_missing": 3, "missing": 205, "protocol_only": 155,
        })

    def test_retain_printed_values_and_source_scope(self):
        # Rows in Qwen3-ASR Table 3, not the later ablation table.
        for model, old, original in [
            ("Qwen3-ASR-1.7B", 3.91, 4.58),
            ("Qwen3-ASR-0.6B", 4.41, 6.00),
            ("Whisper-large-v3", 7.91, 4.87),
        ]:
            r = self.cell(model, "mls_en_wer", "multilingual_qwen3")
            self.assertEqual((r["review"], json.loads(r["value"]), json.loads(r["reviewed_value"])),
                             ("corrected", old, original))
            self.assertIn("2601.21337v1#S4.T3", r["source"])
        # Sesame1B: the published overall score is not the Emotions result.
        s = self.cell("Sesame CSM-1B", "emotions_pct", "emergent_tts")
        self.assertEqual((s["value"], s["reviewed_value"]), ("15.96", "7.32"))
        t = self.cell("Sesame CSM-1B", "overall_pct", "emergent_tts")
        self.assertEqual((t["value"], t["reviewed_value"]), ("null", "15.96"))
        f = self.cell("Fish Audio S2", "zh_wer_pct", "multilingual_tts")
        self.assertEqual(f["review"], "corrected_context")
        self.assertIn("CV3-Eval", f["locator"])
        g = self.cell("IBM Granite-Speech-5.0-470M-TurboCTC (Paper 7-set robust FT)",
                      "rtfx_h200", "paper_7set")
        self.assertEqual((g["reviewed_metric"], g["reviewed_value"]), ("rtfx_h100", "13715"))
        self.assertIn("batch 128", g["locator"])

    def test_june_seven_excludes_tedlium_and_cannot_supply_december_throughput(self):
        # Qwen3-ASR-1.7B-hf card, 26 June 2026, AMI through VoxPopuli.
        rates = [9.26, 9.88, 7.25, 1.24, 2.92, 2.58, 5.99]
        june = self.cell("Qwen3-ASR-1.7B", "avg_wer_pct", "matrix_1_open_asr_leaderboard/entries/")
        self.assertEqual(june["review"], "corrected_context")
        self.assertEqual(june["reviewed_metric"], "hf_2026_06_26_avg7_wer_pct")
        self.assertEqual(float(june["reviewed_value"]), round(sum(rates) / len(rates), 2))
        self.assertIn("without TED-LIUM", june["locator"])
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
        missing = self.cell("Ultravox v0.7", "turn_take_rate_pct", "bench_v3")
        self.assertEqual((missing["review"], float(missing["reviewed_value"])), ("supplemented", 96.0))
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
