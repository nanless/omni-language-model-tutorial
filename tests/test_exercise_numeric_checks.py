"""Validate the complete exercise ledger and reject plausible false matches."""
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
import json
import math
from pathlib import Path
import re
import unittest
from unittest.mock import patch

from codes.chapters.ch04 import chapter04_experiments as schedule
from scripts import exercise_transfer_checks as variants, review_exercises
from scripts.exercise_numeric_checks import CASES, matches, verify_result
from scripts.exercise_numeric_checks_v3 import V3_CASES
from scripts.manifest_utils import (
    all_appendix_entries,
    chapter_file_prefix,
    is_v3_active,
    load_manifest,
    quality_floors,
    v3_architecture,
)
from scripts.review_exercises import exercises, transfer_cases, verified_exercises

_ROOT = Path(__file__).resolve().parents[1]
_V3_REGISTRY_PATH = _ROOT / "schema" / "exercise_registry_v3.json"
_MIN_BOOK_EXERCISES_BASE = 338
_MIN_CLI_SPECS_BASE = 338

# English prompt markers that explicitly classify a tier-4 exercise as paper/run/proof
# even when a Phase A Chinese rewrite folds the exercise and drops its parenthetical mode tag.
EN_EXPLICIT_NON_TRANSFER_RE = re.compile(
    r"\*\*Problem\*\*\s*\([^)]*(?:hand\s+math|paper|derivation|zero-GPU|experiment|simulation|capstone)[^)]*\)"
    r"|\[[^\]]*(?:derivation|experiment|simulation|hand\s+math|zero-GPU|paper|proof)[^\]]*\]",
    re.IGNORECASE,
)


def _min_book_exercises() -> int:
    manifest = load_manifest(_ROOT)
    floor = int(quality_floors(manifest).get("min_exercises", _MIN_BOOK_EXERCISES_BASE))
    if is_v3_active(manifest):
        v3_floors = v3_architecture(manifest).get("quality_floors_v3")
        if isinstance(v3_floors, dict) and isinstance(v3_floors.get("min_exercises"), int):
            floor = max(floor, int(v3_floors["min_exercises"]))
    return max(_MIN_BOOK_EXERCISES_BASE, floor)


def _load_v3_registry() -> dict:
    if not _V3_REGISTRY_PATH.is_file():
        return {}
    try:
        data = json.loads(_V3_REGISTRY_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _appendix_entries_by_id() -> dict[str, dict]:
    return {str(entry["id"]): entry for entry in all_appendix_entries(load_manifest(_ROOT))}


def _resolve_appendix_exercise_id(
    appendix_id: str,
    index: int,
    *,
    field_hint: str | None = None,
    rows_by_id: dict[str, dict] | None = None,
) -> str:
    """Resolve an appendix exercise ID dynamically from `all_appendix_entries()` or observed fields."""
    entries = _appendix_entries_by_id()
    entry = entries.get(appendix_id)
    if entry is None:
        raise KeyError(f"Appendix entry {appendix_id!r} not found in manifest_utils.all_appendix_entries()")
    prefix = chapter_file_prefix(entry)
    candidate = f"E{prefix}-{index:02d}"
    if rows_by_id is not None and field_hint:
        row = rows_by_id.get(candidate)
        if row is not None and any(c["field"] == field_hint for c in row["checks"]):
            return candidate
        for key, r in rows_by_id.items():
            if any(c["field"] == field_hint for c in r["checks"]):
                return key
    if candidate in CASES and (rows_by_id is None or candidate in rows_by_id):
        return candidate
    if field_hint:
        for key, case in CASES.items():
            if field_hint not in case.fields:
                continue
            if rows_by_id is None or key in rows_by_id:
                return key
    return candidate


def _unpack_transfer_case(item: tuple) -> tuple[str, str, str, object, object, float]:
    """Support both legacy 5-tuples and v3 6-tuples with per-probe atol."""
    if len(item) == 6:
        key, scenario, field, actual, expected, atol = item
        return key, scenario, field, actual, expected, float(atol)
    if len(item) == 5:
        key, scenario, field, actual, expected = item
        return key, scenario, field, actual, expected, 1e-10
    raise AssertionError(f"Unexpected transfer case tuple length {len(item)}: {item!r}")


def _find_row(rows: list[dict], *, case_key: str | None = None, field_name: str | None = None) -> dict:
    """Locate a verified exercise row by current ID, legacy case/CLI key, or checked field name."""
    if case_key is not None:
        for row in rows:
            if row["id"] == case_key and (
                field_name is None or any(c["field"] == field_name for c in row["checks"])
            ):
                return row
        for row in rows:
            if (row.get("case_key") == case_key or row["cli"] == case_key) and (
                field_name is None or any(c["field"] == field_name for c in row["checks"])
            ):
                return row
    if field_name is not None:
        for row in rows:
            if any(c["field"] == field_name for c in row["checks"]):
                return row
    raise KeyError(f"No verified exercise row matching case_key={case_key!r}, field_name={field_name!r}")


class ExerciseChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = list(verified_exercises())

    def test_complete_registry_and_distinct_merged_fields(self):
        min_book = _min_book_exercises()
        book_rows = [r for r in self.rows if r["book"]]
        cli_only_rows = [r for r in self.rows if r["source"] is None]
        self.assertGreaterEqual(len(book_rows), min_book)
        self.assertGreaterEqual(len(self.rows), len(book_rows))
        self.assertGreaterEqual(len({r["cli"] for r in self.rows}), _MIN_CLI_SPECS_BASE)
        by_id = {r["id"]: r for r in self.rows}
        self.assertEqual(len(by_id), len(self.rows))
        v3_active = is_v3_active(load_manifest(_ROOT))
        reg = _load_v3_registry()
        if v3_active:
            v3_case_keys = {r["case_key"] for r in self.rows if r.get("check_registry") == "v3"}
            self.assertEqual(v3_case_keys, set(V3_CASES))
            covered_legacy_cases: set[str] = set()
            for bucket in (reg.get("active_exercises") or [], reg.get("archived_cli_extensions") or []):
                for item in bucket:
                    if item.get("check_registry", "legacy") != "v3":
                        if item.get("case_key"):
                            covered_legacy_cases.add(str(item["case_key"]))
                        for lk in item.get("legacy_case_keys") or []:
                            covered_legacy_cases.add(str(lk))
            self.assertEqual(covered_legacy_cases, set(CASES))
        else:
            self.assertEqual(set(by_id), set(CASES))

        for row in self.rows:
            self.assertEqual(row["source"] is None, row["book"] is None)
        for row in cli_only_rows:
            self.assertIn(row["id"], (row["cli"], f"CLI:{row['cli']}"))

        archived = reg.get("archived_cli_extensions")
        if isinstance(archived, list):
            archived_ids = {
                str(item["cli_spec_id"])
                for item in archived
                if isinstance(item, dict) and item.get("cli_spec_id")
            }
            reg_counts = reg.get("counts") if isinstance(reg.get("counts"), dict) else {}
            reg_total = reg_counts.get("active_textbook_exercises", 0) + len(archived_ids)
            if archived_ids and len(self.rows) == reg_total:
                self.assertEqual({r["cli"] for r in cli_only_rows}, archived_ids)

        appendices = _appendix_entries_by_id()
        self.assertTrue({"appendix_a", "appendix_b", "appendix_c"} <= set(appendices))

        app_b_10 = _resolve_appendix_exercise_id(
            "appendix_b", 10, field_hint="casc_p95_ms", rows_by_id=by_id
        )
        app_b_06 = _resolve_appendix_exercise_id(
            "appendix_b", 6, field_hint="kv_15min_50hz_gib", rows_by_id=by_id
        )
        self.assertIn(app_b_10, by_id)
        self.assertIn(app_b_06, by_id)
        if not v3_active and by_id[app_b_10]["shared_cli"]:
            self.assertEqual(by_id[app_b_10]["cli"], by_id[app_b_06]["cli"])

        app_c_prefix = chapter_file_prefix(appendices["appendix_c"])
        app_c_06 = _resolve_appendix_exercise_id(
            "appendix_c", 6, field_hint="kkt_budget_err", rows_by_id=by_id
        )
        self.assertIn(app_c_06, by_id)
        expected_app_c_clis = {app_c_06, "23.6"}
        if app_c_prefix.isdigit():
            expected_app_c_clis.add(f"{int(app_c_prefix)}.6")
        self.assertIn(by_id[app_c_06]["cli"], expected_app_c_clis)

        seen = set()
        for row in self.rows:
            self.assertTrue(row["checks"])
            for evidence in row["checks"]:
                pair = row["cli"], evidence["field"]
                self.assertNotIn(pair, seen)
                seen.add(pair)
        self.assertGreaterEqual(len(seen), 751)
        json.dumps(self.rows, ensure_ascii=False, allow_nan=False)

    def test_misplaced_fields_wrong_units_and_missing_data(self):
        app_a_01 = _resolve_appendix_exercise_id("appendix_a", 1, field_hint="ref_probs")
        app_b_02 = _resolve_appendix_exercise_id(
            "appendix_b", 2, field_hint="webrtc_24k_fric_retained"
        )
        for key, invalid in [
            ("E01-08", dict(true_rtf=12/25, fake_window_rtf=12/10, backlog_after_60s_s=12)),
            ("E03-11", dict(mimi_6cb_kbps=.825, mimi_16cb_kbps=2.2, qwen3_tts_12hz_bps=2.2)),
            ("E04-01", dict(worked_example={"flatten": {"global_steps": 4800}, "delay": {"global_steps": 315}},
                            flatten_steps=4800, delay_steps=315)),
            ("E09-15", dict(voicechat_serial_dead_air_ms=1580)),
            ("E16-07", dict(clean_ber=False, clean_p_value=2**-16)),
            (app_a_01, dict(ref_probs=[math.nan, .244728, .090031])),
            (app_b_02, dict(echo_healthy_power=10**(-2.4), echo_bypass_power=10**(-.3))),
        ]:
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                verify_result(key, invalid)

    def test_wrong_input_cannot_pass_just_by_matching_the_first_frame_lag(self):
        fn = schedule.compare_ar_patterns
        with patch.object(schedule, "compare_ar_patterns", wraps=fn) as spy:
            default = schedule._run_e04_01()
        self.assertEqual(spy.call_args_list[0].kwargs, dict(n_frames=100, n_codebooks=8, frame_rate_hz=12.5))
        self.assertEqual(spy.call_args_list[1].kwargs["n_frames"], 300)
        verify_result("E06-01", default)

        def injected(**kwargs):
            if kwargs["n_frames"] == 100:
                kwargs["n_frames"] = 101
            return fn(**kwargs)

        with patch.object(schedule, "compare_ar_patterns", injected):
            mutated = schedule._run_e04_01()
        # The altered input must propagate. A constant answer would not detect the extra frame.
        self.assertEqual(mutated["worked_example"]["delay"]["global_steps"], 108)
        with self.assertRaisesRegex(ValueError, "E06-01"):
            verify_result("E06-01", mutated)

    def test_transfer_includes_all_designated_rows(self):
        counts = Counter()
        v3_probe_count = 0
        for item in transfer_cases():
            key, scenario, field, actual, expected, atol = _unpack_transfer_case(item)
            with self.subTest(key=key, scenario=scenario, field=field):
                self.assertTrue(matches(actual, expected, atol))
            counts[key] += 1
            if re.fullmatch(r"G\d{2}", key):
                v3_probe_count += 1
        self.assertTrue({"00a", "E01-11", "E03-11", "E14-01", "E18-09", "E18-14", "E20-06"} <= counts.keys())
        if is_v3_active(load_manifest(_ROOT)):
            v3_groups = {k for k in counts if re.fullmatch(r"G\d{2}", k)}
            self.assertGreaterEqual(len(v3_groups), 29)
            self.assertGreaterEqual(v3_probe_count, 108)
            legacy_keys = {k for k in counts if not re.fullmatch(r"G\d{2}", k)}
            self.assertGreaterEqual(len(legacy_keys), 24)
            return
        cards = {card["book"] or card["cli"]: card for card in exercises()}
        designated = set()
        for row in self.rows:
            if row["mode"] != "transfer":
                continue
            card = cards[row["id"]]
            en_prompt = card["en"]["prompt"] if card["en"] else ""
            if card["basis"] == "tier" and EN_EXPLICIT_NON_TRANSFER_RE.search(en_prompt):
                continue
            designated.add(row["id"])
        self.assertGreaterEqual(len(designated), 15)
        self.assertTrue(designated <= counts.keys(), f"Missing transfer probes: {sorted(designated - counts.keys())}")

    def test_lists_preserve_entry_identity_not_only_length(self):
        def fields(case_key, field_name):
            row = _find_row(self.rows, case_key=case_key, field_name=field_name)
            return {c["field"]: c["observed"] for c in row["checks"]}

        asr = fields("E04-05", "legacy_8set")
        original = asr["legacy_8set"]
        with self.assertRaisesRegex(ValueError, "legacy_8set"):
            verify_result("E04-05", dict(asr, legacy_8set=[None] * 6))
        changed = list(original)
        changed[1] = dict(changed[1], wer=5.85, rtfx=31.0)
        with self.assertRaisesRegex(ValueError, "legacy_8set"):
            verify_result("E04-05", dict(asr, legacy_8set=changed))
        support = fields("E15-12", "s1_pareto_names")
        with self.assertRaisesRegex(ValueError, "s1_pareto_names"):
            verify_result("E15-12", {"s1_pareto_names": support["s2_pareto_names"],
                                     "s2_pareto_names": support["s1_pareto_names"]})
        with self.assertRaisesRegex(ValueError, "s4_pareto_names"):
            verify_result("E15-13", dict(fields("E15-13", "s4_pareto_names"), s4_pareto_names=["Qwen", "Whisper"]))
        with self.assertRaisesRegex(ValueError, "verified_pareto_frontier"):
            verify_result("E09-16", {"jsd_identical_check": 0, "toy_fdb_metrics": {"bc_tor": .1},
                                     "verified_pareto_frontier": ["Moshi-7B", "Freeze-Omni"]})

    def test_transfer_type_isolation_and_regularization(self):
        def command(key):
            with patch("sys.argv", ["review_exercises.py", "--transfer", "--id", key]), redirect_stdout(StringIO()):
                return review_exercises.main()

        with patch.object(variants, "select_frontend_omni_stack", side_effect=AssertionError("unrelated probe")):
            self.assertEqual(command("E01-11"), 0)
            self.assertEqual(command("E18-09"), 0)
        with patch.object(variants, "select_frontend_omni_stack", side_effect=[{"feasible": 0}, {"feasible": 1}]):
            self.assertEqual(command("E18-14"), 1)
        original = variants.articulatory_inverse_mapping
        with patch.object(variants, "articulatory_inverse_mapping", side_effect=lambda y, a, _: original(y, a, 0)):
            self.assertEqual(command("E20-06"), 1)

    def test_prompt_inputs_are_distinct_from_default_companions(self):
        values = {key: [] for key in ("E14-01", "E18-09")}
        for item in transfer_cases():
            key, _, _, observed, _, _ = _unpack_transfer_case(item)
            if key in values:
                values[key].append(observed)
        self.assertAlmostEqual(values["E14-01"][0], 295.22, places=2)
        self.assertAlmostEqual(values["E18-09"][0] * 1000, .3807, places=4)

    def test_mask_rate_deviation(self):
        row = _find_row(self.rows, case_key="E17-08", field_name="cosine_tau050_mask_prob")
        cosine = next(r["observed"] for r in row["checks"] if r["field"] == "cosine_tau050_mask_prob")
        self.assertAlmostEqual(cosine, 1 - math.sqrt(.5), places=4)
        # A 0.0037 discrepancy is just over one standard error for 20,000 draws.
        z = (.4037 - .4) / math.sqrt(.4 * .6 / 20000)
        self.assertAlmostEqual(z, 1.07, places=2)
        z_cos = (.2946 - cosine) / math.sqrt(cosine * (1 - cosine) / 20000)
        self.assertAlmostEqual(z_cos, .53, places=2)

    def test_pooled_pitch_mean_not_rounded_speaker_prior(self):
        tones = []
        for i in range(20):
            u = i / 19
            tones.extend([220., 150 + 85*u, 165 - 65*math.sin(math.pi*u) + 15*u, 250 - 120*u])
        mean = math.fsum(tones) / 80
        self.assertAlmostEqual(mean, 183.9446, places=4)

        def error(hz):
            residuals = [1200 * math.log2(.15 + .85 * hz / f) for f in tones]
            return math.sqrt(math.fsum(x*x for x in residuals) / 80)

        row = _find_row(self.rows, field_name="sem_1cb_f0_rmse_cents")
        observed = next(c["observed"] for c in row["checks"] if c["field"] == "sem_1cb_f0_rmse_cents")
        self.assertAlmostEqual(error(mean), observed, places=2)
        self.assertGreater(error(185) - observed, 1)
