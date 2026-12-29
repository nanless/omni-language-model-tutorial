"""Offline mutation tests for the frozen benchmark and exercise provenance."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

from scripts.benchmark_evidence import SNAPSHOT, observations
from scripts.check_exercise_catalog import expand_reference, suites
from scripts.figure_dependencies import chart_inputs

ROOT = Path(__file__).resolve().parents[1]


class RevisionContracts(unittest.TestCase):
    def test_identical_scores_in_different_protocols_are_not_verified(self):
        source = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
        for matrix, section, index, field, new_value in [
            (1, "entries", 1, "suite", "revised_9set"),
            (3, "signal_and_perceptual_table", 1, "causal", 1),
            (4, "entries", 0, "mmau_split", "test-full"),
            (6, "entries", 6, "video_mme_mode", "without audio"),
        ]:
            with self.subTest(field=field):
                tables = copy.deepcopy(source)
                table = next(v for k, v in tables["sota_matrices"].items() if k.startswith(f"matrix_{matrix}_"))
                table[section][index][field] = new_value
                with self.assertRaisesRegex(ValueError, field):
                    list(observations(tables))

        # A generic "entries" key under another matrix cannot supply the missing row.
        tables = source["sota_matrices"]
        moved = tables["matrix_4_audio_understanding_and_reasoning"]["entries"].pop(0)
        tables["matrix_6_omni_modal_and_long_audio"]["entries"].append(moved)
        with self.assertRaisesRegex(ValueError, "Missing evidence rows"):
            list(observations(source))

    def test_independent_source_values_and_absences(self):
        source = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
        index = list(observations(source))
        self.assertEqual(len({row[1] for row in index}), len(index))
        self.assertTrue(any(row[5] == "missing" and row[4] == "null" for row in index))
        for matrix, subpath, model, key, value in [
            (1, ("hf_2026_06_26_7set_no_tedlium", "entries"), "Qwen3-ASR-1.7B", "rtfx", 836),
            (4, ("entries",), "Qwen3.5-Omni-Plus", "mmau_pct", 80.0),
            (6, ("entries",), "MiniCPM-o 4.5 (9B)", "video_mme_pct", 83.22),
        ]:
            damaged = copy.deepcopy(source)
            node = next(v for k, v in damaged["sota_matrices"].items() if k.startswith(f"matrix_{matrix}_"))
            for part in subpath:
                node = node[part]
            next(row for row in node if row["model"] == model)[key] = value
            with self.assertRaises(ValueError):
                list(observations(damaged))

    def test_packet_time_components(self):
        # Qwen3-TTS v1, Table 2: 0.6B = 93 ms + 4 ms = 97 ms; 1.7B = 97 ms + 4 ms = 101 ms at concurrency 1.
        self.assertEqual(93 + 4, 97)
        self.assertEqual(97 + 4, 101)
        for directory in ["chapters", "chapters_en"]:
            source = next((ROOT / directory).glob("17_*.md")).read_text(encoding="utf-8")
            row = next(line for line in source.splitlines() if "Qwen3-TTS-12Hz" in line and "101 ms" in line)
            for token in ("93 ms", "4 ms", "97 ms", "101 ms"):
                self.assertIn(token, row)

    def test_facade_dependencies(self):
        files = chart_inputs(ROOT, "fig74_ch15_vrpo_block_diffusion.png")
        self.assertIn("codes/chapters/ch16/core/absorbing_mdlm_block.py", files)

    def test_book_identifiers(self):
        ids = {item.id: item.textbook_ids for _, cli in suites() for item in cli.specs}
        self.assertEqual(ids["E22-06"], ("E22-10",))
        self.assertEqual(ids["23.1"], ("E23-01",))
        self.assertEqual(ids["E11-12"], ())
        self.assertEqual(expand_reference("Eq. 23-1..23-2"), {"23-1", "23-2"})
        for bad in ["Eq. 5-5-18", "Eq. 22-1..21-14"]:
            with self.assertRaises(ValueError):
                expand_reference(bad)

    def test_real_trace_invocation(self):
        for lang in ("en", "zh"):
            result = subprocess.run(
                [sys.executable, "-m", "codes.chapters.ch05.chapter05_experiments",
                 "--trace", "--lang", lang, "--exercise", "E05-19,E05-20"],
                capture_output=True, check=True, cwd=ROOT, text=True, encoding="utf-8",
                env=dict(os.environ, PYTHONIOENCODING="utf-8"),
            )
            self.assertIn("37.5%", result.stdout)
            self.assertIn("-1.200", result.stdout)
            self.assertIn("+1.595", result.stdout)
            self.assertIn("[E04-20]", result.stdout)
