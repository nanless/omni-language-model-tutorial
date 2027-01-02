"""Semantic mutation fixtures and cross-condition exercise checks."""

from collections import Counter
import math
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from codes.chapters.ch01 import chapter01_experiments as rate
from codes.chapters.ch02 import chapter02_experiments as front
from codes.chapters.ch03 import chapter03_experiments as codec
from scripts.check_exercise_catalog import suites
from scripts.manifest_utils import (
    is_v3_active,
    is_v4_active,
    load_manifest,
    quality_floors,
    v3_architecture,
    workflow_stage,
)
from scripts.review_bilingual import compare, review_pair
from scripts.review_exercises import exercises, transfer_cases

_MIN_BOOK_EXERCISES_BASE = 338


def _min_book_exercises(manifest: dict | None = None) -> int:
    data = load_manifest() if manifest is None else manifest
    floor = int(quality_floors(data).get("min_exercises", _MIN_BOOK_EXERCISES_BASE))
    if is_v3_active(data):
        v3_floors = v3_architecture(data).get("quality_floors_v3")
        if isinstance(v3_floors, dict) and isinstance(v3_floors.get("min_exercises"), int):
            floor = max(floor, int(v3_floors["min_exercises"]))
    return max(_MIN_BOOK_EXERCISES_BASE, floor)


class ReviewSignals(TestCase):
    def test_semantic_mutations(self):
        for left, right, marker in [
            ("正数", "negative", "positive"),
            ("若输入为 -3 ms", "if the input is 3 ms", "sign"),
            ("上界为 100", "lower bound is 100", "upper_bound"),
            ("仅当 x>0", "if x>0", "only_if"),
            ("假设同一设备", "the same device", "assumption"),
            ("x ≤ 10", "x > 10", "inequality"),
            ("10 毫秒", "10 s", "unit"),
        ]:
            self.assertIn(marker, compare(left, right))
        self.assertEqual(compare("至少 1{,}000.0 毫秒", "at least 1,000 ms"), [])
        self.assertEqual(compare("当且仅当", "if and only if"), [])

    def test_context_and_wrong_figure(self):
        zh = ("## 1. 标签\n\n假设 $x=-3$ 毫秒。[^1]\n\n"
              "| 量 | 值 |\n| :-: | --- |\n| 上界 | 4 |\n"
              "\n$$x>0\\tag{1-2}$$\n\n$$x=1$$\n"
              "\n```py\n## skipped\n$$y$$\n```\n\n![图 8](../figures/fig09_wrong.png)\n")
        en = zh.replace("假设", "").replace("上界", "lower bound").replace("1-2", "1-3")
        records, errors = review_pair("zh", "en", zh, en)
        self.assertTrue(any("figure 8 links to 09" in error for error in errors))
        self.assertTrue(any("Tag mismatch" in error for error in errors))
        section, = [r for r in records if r["kind"] == "section"]
        self.assertIn("assumption", section["checks"][0][2])
        self.assertEqual(section["evidence"][0]["footnotes"], [3])
        self.assertEqual(section["evidence"][0]["first_math"]["x=-3"], 3)
        table, = [r for r in records if r["kind"] == "table"]
        self.assertIn("upper_bound", table["checks"][0][1])
        self.assertEqual([r["tag"] for r in records if r["kind"] == "equation"], ["1-2", ""])


class IndependentCases(TestCase):
    def test_main_inputs_and_companion_cases(self):
        manifest = load_manifest()
        stage = workflow_stage(manifest)
        min_book = _min_book_exercises(manifest)
        cards = list(exercises())
        book_ids = {r["book"] for r in cards if r["book"]}
        self.assertGreaterEqual(len(book_ids), min_book)
        self.assertGreaterEqual(len(cards), len(book_ids))
        self.assertEqual({r["mode"] for r in cards}, {"paper", "run", "transfer", "proof"})
        langs = ("zh",) if stage == "zh_rewrite" else ("zh", "en")
        for card in cards:
            if card["book"]:
                for lang in langs:
                    self.assertIsNotNone(card[lang], f"Missing {lang} prompt for {card['book']}")
                    self.assertIn(card["book"], card[lang]["prompt"].upper())
                self.assertIsNone(card["extension_command"])
            else:
                self.assertIsNone(card["primary_command"])
                self.assertIn(card["cli"], card["extension_command"])
        v3_reg_active = is_v3_active(manifest) or is_v4_active(manifest)
        shared_specs = [
            spec
            for _, cli in suites(include_v3=v3_reg_active)
            for spec in cli.specs
            if len(spec.textbook_ids) > 1
        ]
        expected_shared = sum(len(spec.textbook_ids) for spec in shared_specs)
        shared_cards = [c for c in cards if c["shared_cli"]]
        if v3_reg_active:
            self.assertEqual(len(shared_cards), len(shared_specs))
            self.assertEqual({c["cli"] for c in shared_cards}, {spec.id for spec in shared_specs})
            self.assertEqual(sum(len(c["legacy_case_keys"]) for c in shared_cards), expected_shared)
            for card in shared_cards:
                self.assertGreaterEqual(
                    len(card["legacy_case_keys"]), 2,
                    f"shared_cli card {card['cli']} has < 2 legacy_case_keys",
                )
        else:
            self.assertEqual(len(shared_cards), expected_shared)
            shared_groups = Counter(c["cli"] for c in shared_cards)
            for cli_id, count in shared_groups.items():
                self.assertGreaterEqual(count, 2, f"shared_cli group {cli_id} has < 2 cards")
        for case in transfer_cases():
            key, scenario, field, got, expected = case[:5]
            atol = case[5] if len(case) >= 6 else None
            with self.subTest(key=key, scenario=scenario, field=field):
                if atol is None:
                    self.assertAlmostEqual(got, expected, places=9)
                elif isinstance(expected, (bool, str)) or isinstance(got, (bool, str)):
                    self.assertEqual(got, expected)
                elif isinstance(expected, (list, tuple)) and isinstance(got, (list, tuple)):
                    self.assertEqual(len(got), len(expected))
                    for g_item, e_item in zip(got, expected):
                        self.assertAlmostEqual(g_item, e_item, delta=atol)
                elif atol == 0.0:
                    self.assertEqual(got, expected)
                else:
                    self.assertAlmostEqual(got, expected, delta=atol)

    def test_bilingual_exercise_prompts_synced(self):
        manifest = load_manifest()
        if workflow_stage(manifest) == "zh_rewrite":
            self.skipTest("workflow_stage == 'zh_rewrite': skipping full bilingual exercise sync check")
        cards = list(exercises())
        book_cards = [c for c in cards if c["book"]]
        self.assertGreaterEqual(len(book_cards), _min_book_exercises(manifest))
        for card in book_cards:
            self.assertIsNotNone(card["zh"], f"Missing zh prompt for {card['book']}")
            self.assertIsNotNone(card["en"], f"Missing en prompt for {card['book']}")
            self.assertIn(card["book"], card["zh"]["prompt"].upper())
            self.assertIn(card["book"], card["en"]["prompt"].upper())

    def test_sarcasm_input_and_constant_output(self):
        run = rate._run_e01_11
        actual = rate.dpi_prosody_bottleneck_loss
        with patch.object(rate, "dpi_prosody_bottleneck_loss", wraps=actual) as spy:
            result = run()
        self.assertEqual(spy.call_args_list[0].kwargs, dict(p_irony=.25, acoustic_error=0, asr_error=0))
        self.assertAlmostEqual(result["p25_I_text_bits"], 1 + .25 * math.log2(.25) + .75 * math.log2(.75), places=6)

        def always_literal(**kwargs):
            return actual(**dict(kwargs, p_irony=0))

        # Recompute at another valid input through the same result path. A
        # constant in place of the first computed field would fail this test.
        with patch.object(rate, "dpi_prosody_bottleneck_loss", always_literal):
            changed = run()
        self.assertEqual(changed["p25_I_text_bits"], 1)
        self.assertEqual(changed["p25_loss_pct"], 0)

    def test_seed_and_input_even_if_scalar_result_matches(self):
        # Reconstruct all frame features, so a changed seed producing identical
        # majority counts cannot pass just by agreeing on the scalar scores.
        rng = np.random.default_rng(2026)
        p = np.repeat(np.eye(4), 16, axis=0)
        s = np.tile(np.eye(4), (16, 1))
        noise = rng.normal(size=(64, 4)) * .15
        expected = [.85 * s + .15 * p + noise, .15 * s + .85 * p + noise,
                    .35 * s + .65 * p + rng.normal(size=(64, 4)) * .25]
        with patch.object(front, "kmeans_fit_deterministic", wraps=front.kmeans_fit_deterministic) as spy:
            front._run_e02_11()
        for call, target in zip(spy.call_args_list, expected, strict=True):
            self.assertEqual(call.kwargs["seed"], 7)
            self.assertEqual(call.args[1], 4)
            np.testing.assert_allclose(call.args[0], target)

    def test_units_and_field_identity(self):
        # Qwen and Mimi-16 share the same default bit rate. Perturb their common
        # measurement and verify that one field is bps and the other is kbps.
        original = codec.codec_bitrate_bps

        def doubled_rate(frame_rate, vocab):
            return original(frame_rate * 2, vocab)
        with patch.object(codec, "codec_bitrate_bps", doubled_rate):
            changed = codec._run_e03_11()
        self.assertEqual(changed["qwen3_tts_12hz_bps"], 4400)
        self.assertEqual(changed["mimi_16cb_kbps"], 4.4)
        self.assertEqual(changed["focalcodec_bps"], 325)
        self.assertEqual(changed["single_codec_bps"], 609.375)
