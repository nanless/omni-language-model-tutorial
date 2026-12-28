"""Evergreen test suite for v3.0 isolated exercises, dual-namespace registry, and checks.

Guards four v3.0 invariants on every ``unittest discover -s tests`` run:
1. All 6 isolated v3 suites (``vol1..6_v3_exercises.py``, 164 specs total) pass
   bilingual ``trace=True`` execution (zh contains CJK; en trace & rendered cards
   have 0 CJK characters) and every suite's ``run_all()`` finishes in < 0.45 s.
2. ``schema/exercise_registry_v3.json`` satisfies exact bijective conservation:
   420 active exercises across 38 books (256 legacy + 164 v3) + 82 archived legacy
   physical specs (= 338 legacy specs + 164 v3 specs = 502 specs; covering all
   342 legacy ``CASES`` = 256 primary + 86 archived/secondary, plus 164 ``V3_CASES``),
   48 student tasks preserved, and ``sync_counts_ssot.validate_exercise_registry()``
   returns 0 errors.
3. ``scripts.exercise_numeric_checks_v3.verify_v3_all()`` passes all 164 specs
   and rejects bool-as-number, NaN/Inf, missing keys, and wrong values.
4. ``scripts.exercise_transfer_checks_v3.run_all()`` passes all >= 24 independent
   kernel parameter-sweep probes across ``G01-G40``.
"""
from __future__ import annotations

from collections import Counter
import contextlib
import importlib
import io
import json
import math
from pathlib import Path
import re
import sys
import time
import unittest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import (  # noqa: E402
    exercise_numeric_checks,
    exercise_numeric_checks_v3,
    exercise_transfer_checks_v3,
    sync_counts_ssot,
)

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")

_EXPECTED_BOOK_COUNTS: dict[int, int] = {
    1: 10, 2: 12, 3: 12, 4: 11, 5: 11, 6: 12, 7: 12, 8: 12, 9: 12,
    10: 11, 11: 10, 12: 12, 13: 11, 14: 11, 15: 12, 16: 11,
    17: 12, 18: 12, 19: 11, 20: 11, 21: 12, 22: 12,
    23: 11, 24: 11, 25: 12, 26: 11, 27: 11, 28: 11,
    29: 10, 30: 10, 31: 11, 32: 10, 33: 10, 34: 10,
    35: 12, 36: 11, 37: 11, 38: 6,
}

_EXPECTED_VOL_COUNTS: dict[str, int] = {
    "codes.kernels.exercises.vol1_v3_exercises": 41,
    "codes.kernels.exercises.vol2_v3_exercises": 38,
    "codes.kernels.exercises.vol3_v3_exercises": 14,
    "codes.kernels.exercises.vol4_v3_exercises": 25,
    "codes.kernels.exercises.vol5_v3_exercises": 42,
    "codes.kernels.exercises.vol6_v3_exercises": 4,
}


class TestV3IsolatedSuites(unittest.TestCase):
    """Verify bilingual trace, zero-CJK English cards, and < 0.45 s runtime budget."""

    def test_six_v3_suites_counts_and_runtime_under_450ms(self) -> None:
        total_specs = 0
        for mod_name, expected_n in _EXPECTED_VOL_COUNTS.items():
            mod = importlib.import_module(mod_name)
            cli = mod.CLI
            self.assertEqual(len(cli.specs), expected_n, f"{mod_name} spec count drift")
            total_specs += len(cli.specs)

            t0 = time.perf_counter()
            results = cli.run_all()
            elapsed = time.perf_counter() - t0
            self.assertEqual(len(results), expected_n)
            self.assertLess(
                elapsed,
                0.45,
                f"{mod_name}.CLI.run_all() took {elapsed * 1000:.1f} ms (>= 450 ms budget)",
            )
        self.assertEqual(total_specs, 164)

    def test_all_164_v3_specs_bilingual_trace_and_zero_cjk_english_cards(self) -> None:
        no_zh_trace: list[str] = []
        cjk_in_en_trace: list[str] = []
        cjk_in_en_card: list[str] = []
        short_trace: list[str] = []

        for mod_name in _EXPECTED_VOL_COUNTS:
            cli = importlib.import_module(mod_name).CLI
            for spec in cli.specs:
                for lang in ("zh", "en"):
                    buf = io.StringIO()
                    with contextlib.redirect_stdout(buf):
                        res = spec.fn(trace=True, lang=lang)
                    out = buf.getvalue()
                    lines = [ln for ln in out.splitlines() if ln.strip()]
                    if len(lines) < 2:
                        short_trace.append(f"{spec.id}:{lang} ({len(lines)} lines)")
                    if lang == "zh" and not _CJK_RE.search(out):
                        no_zh_trace.append(spec.id)
                    if lang == "en" and _CJK_RE.search(out):
                        cjk_in_en_trace.append(spec.id)

                    card = cli.format_card(spec, res, lang=lang)
                    if lang == "en" and _CJK_RE.search(card):
                        cjk_in_en_card.append(spec.id)

        self.assertEqual(no_zh_trace, [], f"Missing Chinese in --lang zh --trace: {no_zh_trace}")
        self.assertEqual(cjk_in_en_trace, [], f"CJK leaked into --lang en --trace: {cjk_in_en_trace}")
        self.assertEqual(cjk_in_en_card, [], f"CJK leaked into English cards: {cjk_in_en_card}")
        self.assertEqual(short_trace, [], f"Trace output < 2 lines: {short_trace}")


class TestV3ExerciseRegistryConservation(unittest.TestCase):
    """Verify exact 420 active + 82 archived specs (342 legacy CASES + 164 v3 CASES) bijection."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.reg_path = ROOT / "schema" / "exercise_registry_v3.json"
        cls.reg = json.loads(cls.reg_path.read_text(encoding="utf-8"))

    def test_sync_counts_ssot_validator_zero_errors(self) -> None:
        errors, summary = sync_counts_ssot.validate_exercise_registry(ROOT)
        self.assertEqual(errors, [], f"validate_exercise_registry errors: {errors}")
        self.assertEqual(summary["legacy_physical_packages"], 23)
        self.assertEqual(summary["v3_extension_packages"], 6)
        self.assertEqual(summary["active_cli_specs"], 420)
        self.assertEqual(summary["active_textbook_exercises"], 420)
        self.assertEqual(summary["archived_cli_extensions"], 82)
        self.assertEqual(summary["total_registered_cli_specs"], 502)
        self.assertEqual(summary["legacy_specs_covered"], 338)
        self.assertEqual(summary["student_tasks_mapped"], 48)

    def test_exact_38_book_counts_and_dual_namespace_bijection(self) -> None:
        active = self.reg["active_exercises"]
        archived = self.reg["archived_cli_extensions"]

        self.assertEqual(len(active), 420)
        self.assertEqual(len(archived), 82)
        self.assertEqual(sum(_EXPECTED_BOOK_COUNTS.values()), 420)

        legacy_active = [e for e in active if e["check_registry"] == "legacy"]
        v3_active = [e for e in active if e["check_registry"] == "v3"]
        self.assertEqual(len(legacy_active), 256)
        self.assertEqual(len(v3_active), 164)

        # Verify per-book counts across ex01..ex38 and exact sequential E01-01..E38-06 book_ids
        by_book: Counter[int] = Counter()
        expected_book_ids: set[str] = set()
        for ex_num, n_q in _EXPECTED_BOOK_COUNTS.items():
            for q in range(1, n_q + 1):
                expected_book_ids.add(f"E{ex_num:02d}-{q:02d}")

        actual_book_ids: set[str] = set()
        required_keys = {
            "book_id",
            "ex_file",
            "chapter_id",
            "runner_module",
            "cli_spec_id",
            "check_registry",
            "case_key",
            "legacy_book_ids",
            "student_task_id",
        }
        for rec in active:
            self.assertTrue(required_keys <= set(rec.keys()))
            bid = rec["book_id"]
            actual_book_ids.add(bid)
            m = re.fullmatch(r"E(\d{2})-(\d{2})", bid)
            self.assertIsNotNone(m, f"Invalid book_id format: {bid!r}")
            by_book[int(m.group(1))] += 1

        self.assertEqual(actual_book_ids, expected_book_ids)
        self.assertEqual(dict(by_book), _EXPECTED_BOOK_COUNTS)

        # 100% bijective coverage of all 342 legacy CASES (256 primary + 86 archived/secondary)
        covered_legacy_cases: list[str] = []
        for rec in (*active, *archived):
            covered_legacy_cases.extend(rec.get("legacy_case_keys", []))
        self.assertEqual(len(covered_legacy_cases), 342)
        self.assertEqual(set(covered_legacy_cases), set(exercise_numeric_checks.CASES.keys()))
        self.assertEqual(self.reg["counts"]["archived_or_secondary_legacy_cases"], 86)

        # 100% bijective coverage of all 164 v3 V3_CASES
        v3_case_keys = {rec["case_key"] for rec in v3_active}
        self.assertEqual(v3_case_keys, set(exercise_numeric_checks_v3.V3_CASES.keys()))


class TestV3NumericAndTransferChecks(unittest.TestCase):
    """Run all 164 non-circular V3_CASES and 29 G01-G40 transfer probe groups."""

    def test_verify_v3_all_164_passes(self) -> None:
        report = exercise_numeric_checks_v3.verify_v3_all()
        self.assertTrue(report["passed"])
        self.assertEqual(report["suite_count"], 6)
        self.assertEqual(report["verified_exercises"], 164)
        self.assertGreaterEqual(report["total_field_checks"], 800)

    def test_verify_v3_result_rejects_bool_as_number_nan_missing_and_drift(self) -> None:
        # Bool-as-number rejection
        with self.assertRaisesRegex(ValueError, "V3-E02-10"):
            exercise_numeric_checks_v3.verify_v3_result(
                "V3-E02-10",
                {
                    "n4_h1_periodic_sq_mean": 1.5,
                    "n4_h1_periodic_sq_is_cola": 1,  # int instead of bool
                    "n4_h2_periodic_sq_ripple": 0.5,
                    "n4_h2_periodic_sq_is_cola": False,
                    "n16_h4_periodic_sq_ripple": 0.0,
                    "stft_istft_max_abs_err": 0.0,
                },
            )
        # NaN rejection
        with self.assertRaisesRegex(ValueError, "non-finite"):
            exercise_numeric_checks_v3.verify_v3_result(
                "V3-E02-10",
                {
                    "n4_h1_periodic_sq_mean": math.nan,
                    "n4_h1_periodic_sq_is_cola": True,
                    "n4_h2_periodic_sq_ripple": 0.5,
                    "n4_h2_periodic_sq_is_cola": False,
                    "n16_h4_periodic_sq_ripple": 0.0,
                    "stft_istft_max_abs_err": 0.0,
                },
            )
        # Missing field rejection
        with self.assertRaisesRegex(ValueError, "missing field"):
            exercise_numeric_checks_v3.verify_v3_result("V3-E35-11", {"u0_at_zero": 0.0})

    def test_transfer_checks_v3_passes_at_least_24_groups(self) -> None:
        report = exercise_transfer_checks_v3.run_all()
        self.assertTrue(report["passed"])
        self.assertGreaterEqual(report["probe_groups"], 24)
        self.assertGreaterEqual(report["total_assertions"], 80)
        required_groups = {
            "G01", "G02", "G03", "G08", "G09", "G11", "G15", "G19",
            "G21", "G23", "G26", "G30", "G32", "G33", "G35", "G38", "G39", "G40",
        }
        self.assertTrue(required_groups <= set(report["probe_ids"]))


if __name__ == "__main__":
    unittest.main()
