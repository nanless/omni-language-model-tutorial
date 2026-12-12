"""Semantic mutation fixtures and cross-condition exercise checks."""

import math
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from codes.chapters.ch01 import chapter01_experiments as rate
from codes.chapters.ch02 import chapter02_experiments as front
from codes.chapters.ch03 import chapter03_experiments as codec
from scripts.review_bilingual import compare, review_pair
from scripts.review_exercises import exercises, transfer_cases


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
        cards = list(exercises())
        self.assertEqual(len(cards), 342)
        self.assertEqual(len({r["book"] for r in cards if r["book"]}), 338)
        self.assertEqual({r["mode"] for r in cards}, {"paper", "run", "transfer", "proof"})
        for card in cards:
            if card["book"]:
                for lang in ("zh", "en"):
                    self.assertIn(card["book"], card[lang]["prompt"].upper())
                self.assertIsNone(card["extension_command"])
            else:
                self.assertIsNone(card["primary_command"])
                self.assertIn(card["cli"], card["extension_command"])
        self.assertEqual(sum(c["shared_cli"] for c in cards), 8)
        for key, scenario, field, got, expected in transfer_cases():
            with self.subTest(key=key, scenario=scenario, field=field):
                self.assertAlmostEqual(got, expected, places=9)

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
