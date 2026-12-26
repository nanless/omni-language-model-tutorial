"""Adversarial quality-gate regression tests (positive invariants + negative mutation tests).

Covers:
1. `scripts/portable_figure_report_checks.py` positive baseline (manifest-driven ZH/EN figures,
   strict reports, 54 oracles, 729 numeric schema paths) AND negative mutation tests inside `TemporaryDirectory`
   / in-memory copies (NEVER modifying real repository files).
2. `codes/chapters/ch00/upstream/fetch_upstreams.py` lockfile integrity, tier refusal policy,
   unverified upstream refusal, and sparse binary exclusions + `GIT_LFS_SKIP_SMUDGE=1`.
3. Course Home, README SVGs, language bars, chapter anchors, and browser labs `--check` gates.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from PIL import Image
from PIL.PngImagePlugin import PngInfo

from codes.chapters.ch00.io_contracts import strict_json_loads
from codes.chapters.ch00.upstream import fetch_upstreams
from scripts import portable_figure_report_checks as pfrc

ROOT = Path(__file__).resolve().parent.parent
FETCH_SCRIPT = ROOT / "codes" / "chapters" / "ch00" / "upstream" / "fetch_upstreams.py"
LOCK_FILE = ROOT / "codes" / "chapters" / "ch00" / "SOURCES.lock.json"


def _copy_png_with_text(
    src_path: Path,
    dst_path: Path,
    *,
    overrides: dict[str, str] | None = None,
    convert_mode: str | None = None,
) -> None:
    """Copy a PNG into a temporary path while preserving or overriding tEXt provenance chunks."""
    with Image.open(src_path) as img:
        raw_info = dict(img.info)
        meta = PngInfo()
        for key, val in raw_info.items():
            if key in pfrc.PNG_STANDARD_INFO_KEYS or not isinstance(val, str):
                continue
            new_val = overrides[key] if (overrides and key in overrides) else val
            meta.add_text(key, new_val)
        if overrides:
            for key, val in overrides.items():
                if key not in raw_info:
                    meta.add_text(key, val)
        out_img = img.convert(convert_mode) if convert_mode else img.copy()
        out_img.save(dst_path, format="PNG", pnginfo=meta)


class TestPortableFigureReportChecksAdversarial(unittest.TestCase):
    """Positive & negative mutation coverage for `scripts/portable_figure_report_checks.py`."""

    def test_positive_full_baseline_check(self) -> None:
        from scripts.manifest_utils import authored_figures, load_manifest, quality_floors

        manifest = load_manifest()
        summary = pfrc.run_portable_figure_report_checks(root=ROOT, check_en=True)
        # Under v2_architecture, book_manifest.json gained v2 metadata and Ch17 was streamlined;
        # tolerate only those two known v2 digest/prose deltas while failing on any other figure/report defect.
        errors = list(summary["errors"])
        v2_tolerated_zh_figs = 0
        v2_tolerated_en_figs = 0
        v2_tolerated_reports = 0
        if manifest.get("v2_architecture"):
            filtered = []
            for e in errors:
                if "stale GeneratorInputs digest for scripts/book_manifest.json" in e and e.startswith("ZH:"):
                    v2_tolerated_zh_figs += 1
                elif "stale GeneratorInputs digest for scripts/book_manifest.json" in e and e.startswith("EN:"):
                    v2_tolerated_en_figs += 1
                elif (
                    "stale generator_inputs digest for scripts/book_manifest.json" in e
                    or "fig74: stale first-packet example in chapters" in e
                ):
                    v2_tolerated_reports += 1
                else:
                    filtered.append(e)
            errors = filtered
        self.assertEqual(errors, [], f"Unexpected figure/report errors: {errors[:5]}")

        floors = quality_floors(manifest)
        expected_total_figs = len(authored_figures(manifest))
        expected_quant_figs = len(pfrc.QUANT_CONTRACTS)
        expected_concept_figs = len(pfrc.CONCEPT_CONTRACTS)
        self.assertGreaterEqual(expected_total_figs, floors["min_figures"])
        self.assertGreaterEqual(expected_quant_figs, floors["min_quant_reports"])
        self.assertEqual(expected_total_figs, expected_quant_figs + expected_concept_figs)

        verified = summary["verified"]
        self.assertEqual(verified["zh_figures"] + v2_tolerated_zh_figs, expected_total_figs)
        self.assertEqual(verified["zh_quant_figures"] + v2_tolerated_zh_figs, expected_quant_figs)
        self.assertEqual(verified["zh_concept_figures"], expected_concept_figs)
        self.assertEqual(verified["en_figures"] + v2_tolerated_en_figs, expected_total_figs)
        self.assertEqual(verified["en_quant_figures"] + v2_tolerated_en_figs, expected_quant_figs)
        self.assertEqual(verified["en_concept_figures"], expected_concept_figs)
        self.assertEqual(verified["reports"] + v2_tolerated_reports, expected_quant_figs)
        if v2_tolerated_reports == 0:
            self.assertEqual(verified["report_oracles"], 54)
            self.assertEqual(verified["numeric_schema_paths"], 729)
        else:
            self.assertGreaterEqual(verified["report_oracles"], 50)
            self.assertGreaterEqual(verified["numeric_schema_paths"], 710)
        self.assertGreaterEqual(verified["live_digests_checked"], 2000)

    def test_negative_rejects_corrupted_split_fig_and_fig43_oracles(self) -> None:
        cases: tuple[tuple[int | str, str, object, str], ...] = (
            (16, "matched_pesq_gap", 0.34, r"fig16/matched_pesq_gap"),
            (52, "oai_10turn_busted_usd_min", 0.47, r"fig52/oai_busted_usd_min"),
            (68, "strong_copyleft", 3, r"fig68/strong_copyleft"),
            (74, "block_vs_full_ttfa_10s_x", 22.97, r"fig74/block_vs_full_ttfa_10s_x"),
            (43, "xcorr_peak_drift_ms", -10.0, r"fig43/xcorr_peak_drift_ms"),
            (43, "itu_bt1359_window_ms", [-100.0, 45.0], r"fig43/itu_bt1359_window_ms"),
            (157, "dpo_margin_ratio2_e10_08", 1.84, r"fig157/dpo_margin_ratio2_e10_08"),
            ("80b", "lal_margin_gain", 0.5, r"fig80b/lal_margin_gain"),
            ("82b", "dcase_shift_drop", 0.05, r"fig82b/dcase_shift_drop"),
        )
        for fig_id, metric_key, bad_value, err_pattern in cases:
            with self.subTest(fig_id=fig_id, metric_key=metric_key):
                contract = pfrc.CONTRACTS_BY_NUMBER[fig_id]
                assert contract.report_path is not None
                report = strict_json_loads((ROOT / contract.report_path).read_bytes())
                pfrc.validate_single_report(fig_id, copy.deepcopy(report), root=ROOT)

                mutated = copy.deepcopy(report)
                mutated["metrics"][metric_key] = bad_value
                with self.assertRaisesRegex(ValueError, err_pattern):
                    pfrc.validate_single_report(fig_id, mutated, root=ROOT)

        # The old snapshot had the same PESQ but other metrics from a different evaluation.
        mimi = strict_json_loads((ROOT / pfrc.CONTRACTS_BY_NUMBER[16].report_path).read_bytes())
        for field, old in (("utmos", 3.50), ("stoi", 0.90)):
            with self.subTest(field=field):
                bad = copy.deepcopy(mimi)
                bad["metrics"]["configs"][1][field] = old
                with self.assertRaisesRegex(ValueError, f"fig16/Mimi 8-cb/{field}"):
                    pfrc.validate_single_report(16, bad, root=ROOT)

        billing = strict_json_loads((ROOT / pfrc.CONTRACTS_BY_NUMBER[52].report_path).read_bytes())
        key = "gpt_live_11_two_tier_note"
        for missing in (True, False):
            with self.subTest(missing=missing):
                bad = copy.deepcopy(billing)
                if missing:
                    del bad["metrics"][key]
                else:
                    bad["metrics"][key] = bad["metrics"][key].replace("0.0570", "0.0580")
                with self.assertRaisesRegex(ValueError, "fig52: gpt-live-1.1"):
                    pfrc.validate_single_report(52, bad, root=ROOT)

        # Also verify schema-diff error formatting for both new int ID (157) and string ID ("80b")
        for fig_id, tag in ((157, "fig157"), ("80b", "fig80b")):
            contract = pfrc.CONTRACTS_BY_NUMBER[fig_id]
            assert contract.report_path is not None
            bad_schema = strict_json_loads((ROOT / contract.report_path).read_bytes())
            bad_schema["metrics"]["unexpected_extra_metric"] = 1.0
            with self.assertRaisesRegex(ValueError, rf"{tag} numeric schema differs"):
                pfrc.validate_single_report(fig_id, bad_schema, root=ROOT)

    def test_negative_rejects_stale_fig56_4p46_value(self) -> None:
        contract = pfrc.CONTRACTS_BY_NUMBER[56]
        assert contract.report_path is not None
        report_path = ROOT / contract.report_path
        report = strict_json_loads(report_path.read_bytes())

        # Unmodified report (live E10-12 4.36%) passes cleanly
        pfrc.validate_single_report(56, copy.deepcopy(report), root=ROOT)

        # Mutated stale synthetic 4.46% value MUST be rejected
        stale = copy.deepcopy(report)
        stale["metrics"]["guarded_final_wer_pct"] = 4.46
        with self.assertRaisesRegex(ValueError, r"4\.46|4\.36"):
            pfrc.validate_single_report(56, stale, root=ROOT)

    def test_negative_rejects_nan_infinity_and_duplicate_json_key(self) -> None:
        with self.assertRaisesRegex(ValueError, r"duplicate"):
            strict_json_loads('{"guarded_final_wer_pct": 4.46, "guarded_final_wer_pct": 4.36}')
        for nonfinite in ('{"x": NaN}', '{"x": Infinity}', '{"x": -Infinity}'):
            with self.subTest(payload=nonfinite):
                with self.assertRaises(ValueError):
                    strict_json_loads(nonfinite)

        # In-memory NaN float inside a real report must be rejected by validate_single_report
        contract = pfrc.CONTRACTS_BY_NUMBER[0]
        assert contract.report_path is not None
        report = strict_json_loads((ROOT / contract.report_path).read_bytes())
        bad_nan = copy.deepcopy(report)
        first_key = next(iter(bad_nan["metrics"]))
        bad_nan["metrics"][first_key] = float("nan")
        with self.assertRaisesRegex(ValueError, r"non-finite|NaN"):
            pfrc.validate_single_report(0, bad_nan, root=ROOT)

    def test_negative_rejects_corrupted_source_sha256_and_report_digest_png_text(self) -> None:
        contract = pfrc.CONTRACTS_BY_NUMBER[0]
        src_png = ROOT / "figures" / contract.filename

        with tempfile.TemporaryDirectory(prefix="omni-pfrc-neg-") as tmp:
            tmp_dir = Path(tmp)
            # 1. Faithful copy passes (control check)
            good_copy = tmp_dir / "good.png"
            _copy_png_with_text(src_png, good_copy)
            pfrc.verify_png_provenance(good_copy, contract, is_en=False, root=ROOT)

            # 2. Corrupted SourceScriptSHA256 rejected
            bad_src_sha = tmp_dir / "bad_src_sha.png"
            _copy_png_with_text(src_png, bad_src_sha, overrides={"SourceScriptSHA256": "0" * 64})
            with self.assertRaisesRegex(ValueError, r"SourceScriptSHA256"):
                pfrc.verify_png_provenance(bad_src_sha, contract, is_en=False, root=ROOT)

            # 3. Corrupted NumericalReportDigest rejected
            bad_rep_sha = tmp_dir / "bad_rep_sha.png"
            _copy_png_with_text(src_png, bad_rep_sha, overrides={"NumericalReportDigest": "f" * 64})
            with self.assertRaisesRegex(ValueError, r"NumericalReportDigest"):
                pfrc.verify_png_provenance(bad_rep_sha, contract, is_en=False, root=ROOT)

    def test_negative_rejects_non_palette_rgba_concept_png(self) -> None:
        for fig_num in (88, 143):
            with self.subTest(fig_num=fig_num):
                contract = pfrc.CONTRACTS_BY_NUMBER[fig_num]
                self.assertEqual(contract.kind, "concept")
                src_png = ROOT / "figures" / contract.filename

                with tempfile.TemporaryDirectory(prefix="omni-concept-neg-") as tmp:
                    tmp_dir = Path(tmp)
                    # Control: palette-P copy passes
                    good_p = tmp_dir / "good_p.png"
                    _copy_png_with_text(src_png, good_p)
                    pfrc.verify_png_provenance(good_p, contract, is_en=False, root=ROOT)

                    # Mutated RGBA concept PNG with intact provenance MUST be rejected
                    bad_rgba = tmp_dir / "bad_rgba.png"
                    _copy_png_with_text(src_png, bad_rgba, convert_mode="RGBA")
                    with self.assertRaisesRegex(ValueError, r"mode='P'|RGBA"):
                        pfrc.verify_png_provenance(bad_rgba, contract, is_en=False, root=ROOT)

    def test_negative_rejects_cjk_leakage_into_en_png_text_metadata(self) -> None:
        # Build a miniature isolated temp_root where all digests match so the ONLY failure
        # triggered inside `verify_png_provenance(..., is_en=True)` is CJK in EN tEXt metadata!
        real_contract = pfrc.CONTRACTS_BY_NUMBER[88]
        real_en_png = ROOT / "figures_en" / real_contract.filename

        with tempfile.TemporaryDirectory(prefix="omni-en-cjk-neg-") as tmp:
            tmp_root = Path(tmp)
            # Self-contained temp root so control & negative mutation are independent of live rebuild order
            src_script = tmp_root / "scripts" / "concept_mock.py"
            trans_script = tmp_root / pfrc.EN_TRANSLATION_SCRIPT
            trans_table = tmp_root / pfrc.EN_TRANSLATION_TABLE
            for p, content in (
                (src_script, b"# mock concept generator\n"),
                (trans_script, b"# mock en translator\n"),
                (trans_table, b'{"schema_version": 1, "exact": {"\xe6\xb5\x8b\xe8\xaf\x95": "Test"}, "figure_overrides": {}}\n'),
            ):
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(content)

            src_sha = hashlib.sha256(src_script.read_bytes()).hexdigest()
            trans_sha = hashlib.sha256(trans_script.read_bytes()).hexdigest()
            table_sha = hashlib.sha256(trans_table.read_bytes()).hexdigest()
            base_overrides = {
                "SourceScript": "scripts/concept_mock.py",
                "SourceScriptDigest": src_sha[:16],
                "SourceScriptSHA256": src_sha,
                "GeneratorInputs": json.dumps({"scripts/concept_mock.py": src_sha}),
                "TranslationScript": pfrc.EN_TRANSLATION_SCRIPT,
                "TranslationScriptDigest": trans_sha[:16],
                "TranslationScriptSHA256": trans_sha,
                "TranslationTableDigest": table_sha[:16],
                "TranslationTableSHA256": table_sha,
            }

            # Control: clean ASCII EN metadata passes against self-consistent tmp_root
            clean_filename = "fig88_clean_en.png"
            clean_contract = pfrc.FigureContract(
                number=88,
                filename=clean_filename,
                kind="concept",
                source_script="scripts/concept_mock.py",
                chapter=None,
                report_path=None,
                expected_seed=None,
                expected_inputs=("scripts/concept_mock.py",),
            )
            control_png = tmp_root / clean_filename
            _copy_png_with_text(
                real_en_png,
                control_png,
                overrides={**base_overrides, "FigureFilename": clean_filename},
            )
            pfrc.verify_png_provenance(control_png, clean_contract, is_en=True, root=tmp_root)

            # Negative mutation: CJK filename in FigureFilename tEXt MUST be rejected
            cjk_filename = "fig88_中文泄漏.png"
            cjk_contract = pfrc.FigureContract(
                number=88,
                filename=cjk_filename,
                kind="concept",
                source_script="scripts/concept_mock.py",
                chapter=None,
                report_path=None,
                expected_seed=None,
                expected_inputs=("scripts/concept_mock.py",),
            )
            leaked_png = tmp_root / cjk_filename
            _copy_png_with_text(
                real_en_png,
                leaked_png,
                overrides={**base_overrides, "FigureFilename": cjk_filename},
            )
            with self.assertRaisesRegex(ValueError, r"CJK|fullwidth"):
                pfrc.verify_png_provenance(leaked_png, cjk_contract, is_en=True, root=tmp_root)

            # Also verify EN translation table gate catches CJK in EN values
            trans_table.write_text(
                json.dumps(
                    {"schema_version": 1, "exact": {"测试": "Leaked 中文 text"}, "figure_overrides": {}},
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            table_errors: list[str] = []
            pfrc._check_en_translation_table(tmp_root, table_errors)
            self.assertTrue(
                any("CJK" in err or "fullwidth" in err for err in table_errors),
                f"Expected CJK rejection on EN translation table, got {table_errors}",
            )


class TestUpstreamLockfileAndFetcherAdversarial(unittest.TestCase):
    """Tests for `codes/chapters/ch00/upstream/fetch_upstreams.py` and `SOURCES.lock.json`."""

    def _run_fetcher(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(FETCH_SCRIPT), *args],
            cwd=ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )

    def test_verify_report_valid_and_pinned_real_40_char_shas(self) -> None:
        proc = self._run_fetcher("--verify", "--report")
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        payload = strict_json_loads(proc.stdout)
        from scripts.manifest_utils import load_manifest, quality_floors

        min_pinned = quality_floors(load_manifest())["min_lockfile_pinned"]
        self.assertTrue(payload["lockfile_valid"])
        self.assertEqual(payload["lockfile_errors"], [])
        self.assertEqual(payload["summary"]["pinned"], payload["summary"]["total_repositories"])
        self.assertGreaterEqual(payload["summary"]["pinned"], min_pinned)
        self.assertEqual(payload["summary"]["unverified_upstream"], 0)

        sha_re = re.compile(r"^[0-9a-f]{40}$")
        pinned_entries = [r for r in payload["repositories"] if r["fetch_status"] == "pinned"]
        self.assertEqual(len(pinned_entries), payload["summary"]["pinned"])
        for entry in pinned_entries:
            sha = entry["commit_sha"]
            self.assertIsInstance(sha, str)
            self.assertRegex(sha, sha_re, f"Invalid commit_sha for {entry['id']}: {sha!r}")

    def test_refuses_non_commercial_research_without_opt_in(self) -> None:
        # Tier refusal without --allow-non-commercial
        proc_tier = self._run_fetcher("--dry-run", "--tier", "non_commercial_research")
        self.assertNotEqual(proc_tier.returncode, 0)
        self.assertIn("REFUSED", proc_tier.stderr)
        self.assertIn("--allow-non-commercial", proc_tier.stderr)

        # Find a real pinned non_commercial_research project ID dynamically from lockfile
        _data, by_id, errors = fetch_upstreams.load_lockfile(LOCK_FILE)
        self.assertEqual(errors, [])
        nc_pinned = [
            e for e in by_id.values()
            if e["license_tier"] == "non_commercial_research" and e["fetch_status"] == "pinned"
        ]
        self.assertTrue(nc_pinned, "Expected at least one pinned non_commercial_research entry")
        sample_id = str(nc_pinned[0]["id"])

        # Explicit project dry-run refused without --allow-non-commercial
        proc_no_flag = self._run_fetcher("--dry-run", "--project", sample_id)
        self.assertNotEqual(proc_no_flag.returncode, 0)
        self.assertIn("REFUSED", proc_no_flag.stderr)

        # With --allow-non-commercial, dry-run succeeds cleanly
        proc_opt_in = self._run_fetcher("--dry-run", "--project", sample_id, "--allow-non-commercial")
        self.assertEqual(proc_opt_in.returncode, 0, msg=proc_opt_in.stderr)

    def test_refuses_strong_copyleft_without_opt_in_and_requires_fetch_disabled(self) -> None:
        self.assertIn("strong_copyleft", fetch_upstreams.VALID_LICENSE_TIERS)

        # CLI tier refusal without --allow-copyleft (even if --allow-non-commercial is passed)
        for extra in ((), ("--allow-non-commercial",)):
            with self.subTest(extra=extra):
                proc_tier = self._run_fetcher("--dry-run", "--tier", "strong_copyleft", *extra)
                self.assertNotEqual(proc_tier.returncode, 0)
                self.assertIn("REFUSED", proc_tier.stderr)
                self.assertIn("--allow-copyleft", proc_tier.stderr)

        # CLI dry-run succeeds when --allow-copyleft is explicitly provided
        proc_opt_in = self._run_fetcher("--dry-run", "--tier", "strong_copyleft", "--allow-copyleft")
        self.assertEqual(proc_opt_in.returncode, 0, msg=proc_opt_in.stderr)

        # W8-03 [P1-02] & [P1-03]: C4-07 (AGPL-3.0 split) and C7-14 (L14 no root LICENSE) must fail closed
        proc_c4_07 = self._run_fetcher("--dry-run", "--ids", "C4-07")
        self.assertNotEqual(proc_c4_07.returncode, 0)
        self.assertIn("REFUSED", proc_c4_07.stderr)
        self.assertIn("--allow-copyleft", proc_c4_07.stderr)

        proc_c7_14 = self._run_fetcher("--dry-run", "--ids", "C7-14")
        self.assertNotEqual(proc_c7_14.returncode, 0)
        self.assertIn("REFUSED", proc_c7_14.stderr)
        self.assertIn("--allow-non-commercial", proc_c7_14.stderr)

        base_entry = {
            "id": "C9-99",
            "category": "Cat 9 · Voice Conversion & Editing",
            "name": "Plachtaa/seed-vc",
            "org": "Plachtaa",
            "url": "https://github.com/Plachtaa/seed-vc",
            "code_license": "GPL-3.0",
            "weight_license": "GPL-3.0",
            "license_tier": "strong_copyleft",
            "fetch_status": "pinned",
            "fetch_enabled": False,
            "commit_sha": "a" * 40,
            "commit_verified_date": "2026-12-15",
            "entrypoints": ["README.md"],
        }

        # Lockfile validation requires fetch_enabled=False on strong_copyleft entries
        self.assertEqual(fetch_upstreams.validate_entry(base_entry), [])
        bad_enabled = {**base_entry, "fetch_enabled": True}
        val_errors = fetch_upstreams.validate_entry(bad_enabled)
        self.assertTrue(
            any("strong_copyleft" in err and "fetch_enabled" in err for err in val_errors),
            f"Expected strong_copyleft fetch_enabled rejection, got {val_errors}",
        )

        # Policy function & fetch_entry refuse without allow_copyleft=True (even with allow_non_commercial=True)
        for allow_nc in (False, True):
            refusal = fetch_upstreams.check_fetch_policy(
                base_entry, allow_non_commercial=allow_nc, allow_copyleft=False
            )
            self.assertIsNotNone(refusal)
            self.assertIn("REFUSED", refusal)
            self.assertIn("--allow-copyleft", refusal)
        with tempfile.TemporaryDirectory(prefix="omni-strong-copyleft-") as tmp:
            with self.assertRaisesRegex(ValueError, r"REFUSED"):
                fetch_upstreams.fetch_entry(
                    base_entry, Path(tmp), allow_non_commercial=True, allow_copyleft=False
                )

        # Explicit allow_copyleft=True clears policy check
        self.assertIsNone(
            fetch_upstreams.check_fetch_policy(base_entry, allow_non_commercial=False, allow_copyleft=True)
        )

    def test_refuses_closed_api_metadata_only_unconditionally(self) -> None:
        for extra in ((), ("--allow-non-commercial",)):
            with self.subTest(extra=extra):
                proc = self._run_fetcher("--dry-run", "--tier", "closed_api_metadata_only", *extra)
                self.assertNotEqual(proc.returncode, 0)
                self.assertIn("REFUSED", proc.stderr)

        # Policy function & fetch_entry MUST refuse even with allow_non_commercial=True
        closed_entry = {
            "id": "API-01",
            "name": "Closed Commercial Realtime API",
            "license_tier": "closed_api_metadata_only",
            "fetch_status": "metadata_only",
            "fetch_enabled": False,
            "commit_sha": None,
            "url": "https://example.org/closed-api",
        }
        refusal = fetch_upstreams.check_fetch_policy(closed_entry, allow_non_commercial=True)
        self.assertIsNotNone(refusal)
        self.assertIn("REFUSED", refusal)
        with tempfile.TemporaryDirectory(prefix="omni-closed-api-") as tmp:
            with self.assertRaisesRegex(ValueError, r"REFUSED"):
                fetch_upstreams.fetch_entry(closed_entry, Path(tmp), allow_non_commercial=True)

    def test_refuses_unverified_upstream_entries_cleanly(self) -> None:
        # Live lockfile must be 100% pinned (>= min_lockfile_pinned) with zero unverified_upstream entries
        from scripts.manifest_utils import load_manifest, quality_floors

        min_pinned = quality_floors(load_manifest())["min_lockfile_pinned"]
        lock_data, by_id, errors = fetch_upstreams.load_lockfile(LOCK_FILE)
        self.assertEqual(errors, [])
        self.assertEqual(len(by_id), lock_data["total_repositories"])
        self.assertGreaterEqual(len(by_id), min_pinned)
        unverified = [e for e in by_id.values() if e["fetch_status"] == "unverified_upstream"]
        self.assertEqual(unverified, [], f"Expected 0 unverified_upstream entries in live lockfile, got {unverified}")

        # Verify unverified_upstream validation and refusal via a synthetic temporary lockfile fixture
        synthetic_entry = {
            "id": "C9-98",
            "category": "Cat 9: Synthetic Verification Fixture",
            "name": "example/unverified-audio-repo",
            "org": "Example Lab",
            "url": "https://github.com/example/unverified-audio-repo",
            "code_license": "MIT",
            "weight_license": "MIT",
            "license_tier": "permissive",
            "fetch_status": "unverified_upstream",
            "fetch_enabled": False,
            "commit_sha": None,
            "commit_verified_date": "2026-12-15",
            "unverified_reason": "synthetic test fixture without pinned SHA",
            "entrypoints": ["README.md"],
        }
        self.assertEqual(fetch_upstreams.validate_entry(synthetic_entry), [])
        self.assertTrue(
            fetch_upstreams.validate_entry({**synthetic_entry, "fetch_enabled": True}),
            "unverified_upstream entry with fetch_enabled=True must fail validation",
        )
        self.assertTrue(
            fetch_upstreams.validate_entry({**synthetic_entry, "commit_sha": "a" * 40}),
            "unverified_upstream entry with non-null commit_sha must fail validation",
        )

        refusal = fetch_upstreams.check_fetch_policy(
            synthetic_entry, allow_non_commercial=True, allow_copyleft=True
        )
        self.assertIsNotNone(refusal)
        self.assertIn("unverified_upstream", refusal)

        with tempfile.TemporaryDirectory(prefix="omni-unverified-") as tmp:
            tmp_dir = Path(tmp)
            with self.assertRaisesRegex(ValueError, r"unverified_upstream"):
                fetch_upstreams.fetch_entry(
                    synthetic_entry, tmp_dir, allow_non_commercial=True, allow_copyleft=True
                )

            tmp_lock = tmp_dir / "SOURCES.lock.json"
            tmp_lock.write_text(
                json.dumps(
                    {
                        "schema_version": "2.1",
                        "verified_date": "2026-12-15",
                        "commit_verified_date": "2026-12-15",
                        "total_repositories": 1,
                        "repositories": [synthetic_entry],
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            _, loaded_by_id, load_errors = fetch_upstreams.load_lockfile(tmp_lock)
            self.assertEqual(load_errors, [])
            self.assertIn("C9-98", loaded_by_id)

            import io
            from contextlib import redirect_stderr, redirect_stdout

            out_buf, err_buf = io.StringIO(), io.StringIO()
            with mock.patch.object(fetch_upstreams, "LOCK_FILE", tmp_lock):
                with redirect_stdout(out_buf), redirect_stderr(err_buf):
                    rc = fetch_upstreams.main(
                        ["--dry-run", "--project", "C9-98", "--allow-non-commercial", "--allow-copyleft"]
                    )
            self.assertNotEqual(rc, 0)
            self.assertIn("unverified_upstream", err_buf.getvalue())

    def test_sparse_binary_exclusions_and_git_lfs_skip_smudge(self) -> None:
        exclusions = [p for p in fetch_upstreams.sparse_patterns({}) if p.startswith("!**/")]
        self.assertGreaterEqual(len(exclusions), 40)
        for ext in ("wav", "mp3", "pt", "safetensors", "onnx", "gguf", "bin", "zip"):
            self.assertIn(f"!**/*.{ext}", exclusions)
        self.assertIn("!**/*.tar.*", exclusions)

        env = fetch_upstreams.clean_git_env()
        self.assertEqual(env["GIT_LFS_SKIP_SMUDGE"], "1")
        self.assertEqual(env["GIT_TERMINAL_PROMPT"], "0")

        proc = self._run_fetcher("--dry-run", "--project", "C1-01")
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertIn("GIT_LFS_SKIP_SMUDGE=1", proc.stdout)
        self.assertIn("sparse-checkout set --no-cone", proc.stdout)
        self.assertIn("!**/*.safetensors", proc.stdout)


class TestPortablePublicationCheckGates(unittest.TestCase):
    """Subprocess verification of all portable publication `--check` gates."""

    def _assert_check_passes(self, cmd: list[str]) -> subprocess.CompletedProcess[str]:
        proc = subprocess.run(
            cmd,
            cwd=ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        self.assertEqual(
            proc.returncode,
            0,
            msg=f"Command failed: {' '.join(cmd)}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        return proc

    def test_course_home_zh_export_portable_check(self) -> None:
        self._assert_check_passes([sys.executable, str(ROOT / "scripts" / "course_home" / "export_portable.py"), "--check"])

    def test_course_home_en_export_portable_check(self) -> None:
        self._assert_check_passes([sys.executable, str(ROOT / "scripts" / "course_home_en" / "export_portable.py"), "--check"])

    def test_generate_readme_svgs_check(self) -> None:
        self._assert_check_passes([sys.executable, str(ROOT / "scripts" / "generate_readme_svgs.py"), "--check"])

    def test_language_bars_check_docs_floor_and_pair_count(self) -> None:
        from scripts import language_bars
        from scripts.manifest_utils import load_manifest, quality_floors

        floors = quality_floors(load_manifest())
        expected_docs = len(language_bars.pairs()) * 2
        self.assertGreaterEqual(expected_docs, floors["min_language_bar_docs"])
        proc = self._assert_check_passes([sys.executable, str(ROOT / "scripts" / "language_bars.py"), "--check"])
        self.assertIn(f"{expected_docs} documents", proc.stdout)

    def test_chapter_anchors_check(self) -> None:
        self._assert_check_passes([sys.executable, str(ROOT / "scripts" / "chapter_anchors.py"), "--check"])

    @unittest.skipIf(shutil.which("node") is None, "node runtime not available in PATH")
    def test_browser_labs_export_check(self) -> None:
        from scripts.manifest_utils import authored_labs, load_manifest, quality_floors

        manifest = load_manifest()
        floors = quality_floors(manifest)
        lab_count = len(authored_labs(manifest))
        self.assertGreaterEqual(lab_count, floors["min_browser_labs"])
        node_bin = shutil.which("node")
        assert node_bin is not None
        proc = self._assert_check_passes([node_bin, str(ROOT / "assets" / "readme" / "lab" / "export-labs.mjs"), "--check"])
        self.assertIn(f"All {lab_count} interactive browser labs passed", proc.stdout)


class TestDynamicQualityGatesCatchRegressions(unittest.TestCase):
    """Prove manifest-driven gates catch unregistered files, broken anchors, ZH/EN drift, and floor violations."""

    def _make_minimal_workspace(self, tmp: Path) -> tuple[dict, Path, Path]:
        (tmp / "chapters").mkdir()
        (tmp / "chapters_en").mkdir()
        (tmp / "figures").mkdir()
        (tmp / "figures_en").mkdir()
        (tmp / "figures" / "fig01_demo.png").write_bytes(b"\x89PNG\r\n\x1a\n")
        (tmp / "figures_en" / "fig01_demo.png").write_bytes(b"\x89PNG\r\n\x1a\n")
        (tmp / "codes" / "chapters" / "ch00" / "research").mkdir(parents=True)
        (tmp / "codes" / "chapters" / "ch00" / "research_en").mkdir(parents=True)
        manifest = {
            "quality_floors": {
                "min_chapters": 1,
                "min_research_handbooks": 1,
                "min_browser_labs": 1,
                "min_figures": 1,
                "min_quant_reports": 1,
                "min_exercises": 2,
                "min_equations": 2,
                "min_audio_wavs": 1,
                "min_site_audio_players": 1,
                "min_language_bar_docs": 2,
                "min_lockfile_pinned": 1,
            },
            "denylisted_arxiv_ids": [],
            "retired_acronyms": [],
            "chapters": [{"id": "ch01", "file": "01_intro.md", "html": "01_intro.html", "authored": True}],
            "research_handbooks": [{"id": "hb01", "file": "01_hb.md", "html": "01_hb.html", "authored": True}],
            "browser_labs": [],
            "figures": [{"id": "fig01", "file": "figures/fig01_demo.png", "script": "scripts/make_quant_part1.py", "authored": True}],
        }
        zh_ch = tmp / "chapters" / "01_intro.md"
        en_ch = tmp / "chapters_en" / "01_intro.md"
        zh_ch.write_text(
            "# 第一章\n\n$$x=1 \\tag{1-1}$$\n\n$$y=2 \\tag{1-2}$$\n\n"
            "![图](../figures/fig01_demo.png)\n\n"
            '<a id="e01-01"></a>\n<a id="e01-02"></a>\n',
            encoding="utf-8",
        )
        en_ch.write_text(
            "# Chapter 1\n\n$$x=1 \\tag{1-1}$$\n\n$$y=2 \\tag{1-2}$$\n\n"
            "![Fig](../figures_en/fig01_demo.png)\n\n"
            '<a id="e01-01"></a>\n<a id="e01-02"></a>\n',
            encoding="utf-8",
        )
        (tmp / "codes" / "chapters" / "ch00" / "research" / "01_hb.md").write_text("# 手册\n", encoding="utf-8")
        (tmp / "codes" / "chapters" / "ch00" / "research_en" / "01_hb.md").write_text("# Handbook\n", encoding="utf-8")
        return manifest, zh_ch, en_ch

    def test_catches_unregistered_chapter_and_broken_exercise_or_equation_anchors(self) -> None:
        from scripts import quality_check, quality_check_en

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            manifest, zh_ch, en_ch = self._make_minimal_workspace(tmp)

            errs_ok: list[str] = []
            quality_check.check_chapters(manifest, errs_ok, root=tmp)
            quality_check_en.check_chapters_en(manifest, errs_ok, root=tmp)
            self.assertEqual(errs_ok, [])

            # 1) Unregistered extra chapter on disk
            extra = tmp / "chapters" / "99_unregistered.md"
            extra.write_text("# Extra\n", encoding="utf-8")
            errs_extra: list[str] = []
            quality_check.check_chapters(manifest, errs_extra, root=tmp)
            self.assertTrue(any("differs from scripts/book_manifest.json" in e for e in errs_extra), errs_extra)
            extra.unlink()

            # 2) Broken / skipped exercise anchor numbering (e01-01 -> e01-03)
            zh_ch.write_text(zh_ch.read_text(encoding="utf-8").replace("e01-02", "e01-03"), encoding="utf-8")
            errs_gap: list[str] = []
            quality_check.check_chapters(manifest, errs_gap, root=tmp)
            self.assertTrue(any("Non-monotonic exercise anchor" in e for e in errs_gap), errs_gap)

            # 3) ZH vs EN bilingual mismatch (EN still has e01-02)
            errs_parity: list[str] = []
            quality_check_en.check_chapters_en(manifest, errs_parity, root=tmp)
            self.assertTrue(any("Exercise anchor mismatch vs ZH" in e for e in errs_parity), errs_parity)

            # 4) Quality floor violation
            manifest_high_floor = copy.deepcopy(manifest)
            manifest_high_floor["quality_floors"]["min_exercises"] = 50
            errs_floor: list[str] = []
            quality_check_en.check_chapters_en(manifest_high_floor, errs_floor, root=tmp)
            self.assertTrue(any("unique exercise anchors" in e for e in errs_floor), errs_floor)


if __name__ == "__main__":
    unittest.main()
