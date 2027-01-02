"""Regression test suite for v3.0 zero-hallucination fact guards and contracts.

Pure offline CPU tests (< 10 s total). All negative-case fixtures are written
strictly inside ``tempfile.TemporaryDirectory`` so neither the main repository
working tree nor ``reports/`` is ever mutated.
"""
from __future__ import annotations

import contextlib
import copy
import hashlib
import io
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import (  # noqa: E402
    audit_arithmetic_consistency,
    audit_audio_real_bench,
    audit_paper_figures,
    build_pdf_en,
    download_pdfs,
    manifest_utils,
    quality_check_en,
    site_search,
    style_lint,
    sync_counts_ssot,
    verify_arxiv_ids,
)


def _run_cli(fn, argv: list[str]) -> tuple[int, str, str]:
    """Invoke a script ``main(argv)`` in-process while capturing stdout/stderr."""
    out_buf = io.StringIO()
    err_buf = io.StringIO()
    with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
        rc = fn(argv)
    return rc, out_buf.getvalue(), err_buf.getvalue()


def _write_rgb_png(path: Path, width: int, height: int) -> tuple[str, int]:
    """Create an opaque RGB PNG and return ``(sha256_hex, byte_size)``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (width, height), (255, 255, 255))
    img.save(path, format="PNG")
    raw = path.read_bytes()
    return hashlib.sha256(raw).hexdigest(), len(raw)


def _valid_ogg_opus_bytes() -> bytes:
    """Build minimal valid OggS + OpusHead bytes satisfying magic-byte checks."""
    return (
        b"OggS"
        + b"\x00" * 24
        + b"OpusHead"
        + b"\x01\x01\x38\x01\x80\xbb\x00\x00\x00\x00\x00"
        + b"\x00" * 16
    )


def _make_paper_entry(
    *,
    fig_id: str,
    filename: str,
    tier: int,
    fmt: str,
    width: int,
    height: int,
    sha256_hex: str,
    license_str: str = "MIT",
    license_source: str = "LICENSE",
    url: str = "https://github.com/example/repo",
    attribution: str = "Example Authors (2026)",
    extra: dict | None = None,
) -> dict:
    entry = {
        "id": fig_id,
        "file": filename,
        "tier": tier,
        "format": fmt,
        "source_type": "repo_figure",
        "license": license_str,
        "license_source": license_source,
        "attribution": attribution,
        "url": url,
        "chapter_id": "ch01",
        "width": width,
        "height": height,
        "sha256": sha256_hex,
    }
    if extra:
        entry.update(extra)
    return entry


# ---------------------------------------------------------------------------
# 1. Six New Guard Scripts (Main-Repo Positive + Isolated Negative Tests)
# ---------------------------------------------------------------------------


class TestVerifyArxivIdsGuard(unittest.TestCase):
    def test_main_repo_check_passes(self) -> None:
        rc, out, err = _run_cli(verify_arxiv_ids.main, ["--check", "--json"])
        self.assertEqual(rc, 0, msg=f"verify_arxiv_ids --check failed: {err}\n{out}")
        report = json.loads(out)
        self.assertTrue(report["passed"])
        self.assertEqual(report["manifest_denylist_size"], 21)
        self.assertEqual(report["r8_denylist_size"], 3)
        self.assertEqual(report["denylist_size"], 24)
        self.assertEqual(report["violations"], [])

    def test_blocks_all_21_plus_3_denylisted_and_unverified_ids(self) -> None:
        manifest = manifest_utils.load_manifest()
        manifest_deny = [str(x).strip() for x in manifest["denylisted_arxiv_ids"]]
        r8_deny = list(verify_arxiv_ids.R8_HISTORICAL_BAD_ARXIV_IDS)
        self.assertEqual(len(manifest_deny), 21)
        self.assertEqual(len(r8_deny), 3)
        all_24_denied = sorted(set(manifest_deny) | set(r8_deny))
        self.assertEqual(len(all_24_denied), 24)

        unverified_id = "2611.99999"
        allowed_id = "2509.17765"

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            allowlist_path = tmp_dir / "allowlist.json"
            allowlist_path.write_text(
                json.dumps({"verified_ids": {allowed_id: {"sources": ["test"]}}}),
                encoding="utf-8",
            )

            # Positive case: only allowlisted ID passes.
            clean_md = tmp_dir / "clean.md"
            clean_md.write_text(f"# Clean\n\nSee arXiv:{allowed_id} for details.\n", encoding="utf-8")
            rc_ok, out_ok, err_ok = _run_cli(
                verify_arxiv_ids.main,
                ["--check", "--files", str(clean_md), "--allowlist", str(allowlist_path), "--json"],
            )
            self.assertEqual(rc_ok, 0, msg=err_ok)
            self.assertTrue(json.loads(out_ok)["passed"])

            # Negative case: all 24 denylisted IDs + 1 unregistered ID must be blocked.
            lines = ["# Denylist & Allowlist Negative Fixture", ""]
            for aid in all_24_denied:
                lines.append(f"- Blocked citation arXiv:{aid}.")
            lines.append(f"- Unregistered citation arXiv:{unverified_id}.")
            lines.append(f"- Valid allowlisted citation arXiv:{allowed_id}.")
            bad_md = tmp_dir / "bad.md"
            bad_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

            rc_bad, out_bad, _ = _run_cli(
                verify_arxiv_ids.main,
                ["--check", "--files", str(bad_md), "--allowlist", str(allowlist_path), "--json"],
            )
            self.assertEqual(rc_bad, 1)
            report = json.loads(out_bad)
            self.assertFalse(report["passed"])

            denied_hits = {v["token"] for v in report["violations"] if v["kind"] == "denylist_arxiv"}
            unverified_hits = {v["token"] for v in report["violations"] if v["kind"] == "unverified_arxiv"}
            self.assertEqual(denied_hits, set(all_24_denied))
            self.assertEqual(unverified_hits, {unverified_id})
            self.assertNotIn(allowed_id, denied_hits | unverified_hits)

            # Poisoned allowlist self-audit: denylisted ID inside allowlist must fail.
            poison_allowlist = tmp_dir / "poison_allowlist.json"
            poison_allowlist.write_text(
                json.dumps({"verified_ids": {allowed_id: {}, r8_deny[0]: {}}}),
                encoding="utf-8",
            )
            rc_poison, out_poison, _ = _run_cli(
                verify_arxiv_ids.main,
                ["--check", "--files", str(clean_md), "--allowlist", str(poison_allowlist), "--json"],
            )
            self.assertEqual(rc_poison, 1)
            poison_kinds = {v["kind"] for v in json.loads(out_poison)["violations"]}
            self.assertIn("allowlist_poison", poison_kinds)


class TestSyncCountsSsotGuard(unittest.TestCase):
    def test_main_repo_check_passes(self) -> None:
        rc, out, err = _run_cli(sync_counts_ssot.main, ["--check"])
        self.assertEqual(rc, 0, msg=f"sync_counts_ssot --check failed: {err}\n{out}")
        self.assertIn("PASS", out)
        self.assertIn("reports=21/21", out)

    def test_datasets_benchmarks_ssot_anchors_and_negative_tampering(self) -> None:
        ssot_path = ROOT / "schema" / "datasets_benchmarks_ssot.json"
        data = json.loads(ssot_path.read_text(encoding="utf-8"))
        b_map = {b["id"]: b for b in data["benchmarks"]}

        self.assertIn("B46", data["tombstones"])
        self.assertIn("B46", b_map)
        self.assertIs(b_map["B46"]["active"], False)
        self.assertEqual(b_map["B46"]["status"], "retracted_tombstone")
        self.assertEqual(b_map["B57"]["name"], "FLEURS-R")
        self.assertEqual(b_map["B59"]["name"], "SEED-TTS-Eval")

        # Negative tampering tests inside an isolated temporary root.
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            (tmp_root / "schema").mkdir()
            (tmp_root / "reports").mkdir()
            (tmp_root / "scripts").mkdir()
            shutil.copy2(ROOT / "reports" / "catalog_readings.tsv", tmp_root / "reports" / "catalog_readings.tsv")
            shutil.copy2(ROOT / "scripts" / "book_manifest.json", tmp_root / "scripts" / "book_manifest.json")

            # Tamper B46 active=True, B57 name, and B59 name.
            tampered = copy.deepcopy(data)
            for b in tampered["benchmarks"]:
                if b["id"] == "B46":
                    b["active"] = True
                elif b["id"] == "B57":
                    b["name"] = "FLEURS-WRONG"
                elif b["id"] == "B59":
                    b["name"] = "WRONG-TTS-EVAL"
            (tmp_root / "schema" / "datasets_benchmarks_ssot.json").write_text(
                json.dumps(tampered, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            errors, _ = sync_counts_ssot.validate_datasets_benchmarks_ssot(tmp_root)
            joined = "\n".join(errors)
            self.assertIn("B46", joined)
            self.assertIn("B57", joined)
            self.assertIn("B59", joined)

    def test_reports_exact_21_file_lock(self) -> None:
        errors_main, files_main = sync_counts_ssot._count_reports_files(ROOT)
        self.assertEqual(errors_main, [])
        self.assertEqual(len(files_main), 21)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            rep = tmp_root / "reports"
            rep.mkdir()

            # 20 files -> must fail.
            for idx in range(20):
                (rep / f"r{idx:02d}.json").write_text("{}\n", encoding="utf-8")
            errs_20, _ = sync_counts_ssot._count_reports_files(tmp_root)
            self.assertTrue(errs_20)
            self.assertIn("expected == 21", errs_20[0])

            # 21 files -> must pass.
            (rep / "r20.json").write_text("{}\n", encoding="utf-8")
            errs_21, files_21 = sync_counts_ssot._count_reports_files(tmp_root)
            self.assertEqual(errs_21, [])
            self.assertEqual(len(files_21), 21)

            # 22 files (e.g. stray scratch report) -> must fail.
            (rep / "stray_notes.md").write_text("# scratch\n", encoding="utf-8")
            errs_22, _ = sync_counts_ssot._count_reports_files(tmp_root)
            self.assertTrue(errs_22)
            self.assertIn("found 22", errs_22[0])


class TestAuditArithmeticConsistencyGuard(unittest.TestCase):
    def test_main_repo_strict_passes(self) -> None:
        rc, out, err = _run_cli(audit_arithmetic_consistency.main, ["--strict"])
        self.assertEqual(rc, 0, msg=f"audit_arithmetic_consistency --strict failed: {err}\n{out}")
        self.assertIn("[OK]", out)

    def test_main_repo_strict_json_enforces_ssot_closure_checks(self) -> None:
        rc, out, err = _run_cli(audit_arithmetic_consistency.main, ["--strict", "--json"])
        self.assertEqual(rc, 0, msg=f"audit_arithmetic_consistency --strict --json failed: {err}\n{out}")
        payload = json.loads(out)
        self.assertEqual(payload["errors"], [])
        ssot = payload["summary"]["ssot"]
        self.assertGreaterEqual(
            ssot["ssot_closure_checks"],
            8,
            msg=f"Guard N-03 SSOT closure checks must not silently no-op: {ssot}",
        )

    def test_sum_check_table_valid_and_tampered(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            v2_manifest = tmp_root / "assets" / "audio" / "v2" / "MANIFEST_V2.json"
            v2_manifest.parent.mkdir(parents=True)
            v2_manifest.write_text(json.dumps({"clips": []}), encoding="utf-8")

            md_path = tmp_root / "doc.md"
            md_path.write_text(
                "# Summary\n\n"
                "<!-- sum-check -->\n"
                "| 分卷 | 章节数 | 时长 |\n"
                "| --- | ---: | ---: |\n"
                "| Vol.1 | 10 | 1.25 s |\n"
                "| Vol.2 | 16 | 2.75 s |\n"
                "| **总计** | **26** | **4.00 s** |\n",
                encoding="utf-8",
            )
            rc_ok, out_ok, err_ok = _run_cli(
                audit_arithmetic_consistency.main,
                ["--strict", "--root", str(tmp_root), "--json"],
            )
            self.assertEqual(rc_ok, 0, msg=err_ok)
            payload_ok = json.loads(out_ok)
            self.assertEqual(payload_ok["errors"], [])
            self.assertEqual(payload_ok["summary"]["markdown"]["sum_check_tables"], 1)
            self.assertEqual(payload_ok["summary"]["markdown"]["sum_check_columns"], 2)

            # Tamper integer summary cell (26 -> 27) and float summary cell (4.00 -> 4.50).
            md_path.write_text(
                "# Summary\n\n"
                "<!-- sum-check -->\n"
                "| 分卷 | 章节数 | 时长 |\n"
                "| --- | ---: | ---: |\n"
                "| Vol.1 | 10 | 1.25 s |\n"
                "| Vol.2 | 16 | 2.75 s |\n"
                "| **总计** | **27** | **4.50 s** |\n",
                encoding="utf-8",
            )
            rc_bad, out_bad, _ = _run_cli(
                audit_arithmetic_consistency.main,
                ["--strict", "--root", str(tmp_root), "--json"],
            )
            self.assertEqual(rc_bad, 1)
            errors = json.loads(out_bad)["errors"]
            self.assertEqual(len(errors), 2)
            self.assertTrue(any("recomputed sum=26 != declared total=27" in e for e in errors))
            self.assertTrue(any("recomputed sum=4 != declared total=4.5" in e for e in errors))


class TestAuditPaperFiguresGuard(unittest.TestCase):
    def test_main_repo_strict_passes(self) -> None:
        rc, out, err = _run_cli(audit_paper_figures.main, ["--strict", "--allow-staged-pool"])
        self.assertEqual(
            rc,
            0,
            msg=f"audit_paper_figures --strict --allow-staged-pool failed: {err}\n{out}",
        )
        self.assertIn("[OK]", out)

    def test_whitelists_and_redline_rejections(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            papers_dir = tmp_root / "figures" / "papers"
            papers_dir.mkdir(parents=True)
            manifest_path = papers_dir / "MANIFEST.json"

            # Positive case: LICENSE-MIT (NVIDIA/personaplex) + Kimi-Audio README.md#License + clean SVG.
            sha_mit, _ = _write_rgb_png(papers_dir / "PF-01.png", 1000, 600)
            sha_kimi, _ = _write_rgb_png(papers_dir / "PF-02.png", 1200, 700)
            svg_ok = papers_dir / "PF-70.svg"
            svg_ok.write_text(
                '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 600">'
                '<rect width="1000" height="600" fill="#ffffff"/>'
                "</svg>\n",
                encoding="utf-8",
            )
            sha_svg = hashlib.sha256(svg_ok.read_bytes()).hexdigest()

            good_figures = [
                _make_paper_entry(
                    fig_id="PF-01",
                    filename="PF-01.png",
                    tier=1,
                    fmt="png",
                    width=1000,
                    height=600,
                    sha256_hex=sha_mit,
                    license_str="MIT",
                    license_source="LICENSE-MIT",
                    url="https://github.com/NVIDIA/personaplex",
                    attribution="NVIDIA/personaplex (MIT)",
                ),
                _make_paper_entry(
                    fig_id="PF-02",
                    filename="PF-02.png",
                    tier=1,
                    fmt="png",
                    width=1200,
                    height=700,
                    sha256_hex=sha_kimi,
                    license_str="MIT",
                    license_source="README.md#License",
                    url="https://github.com/MoonshotAI/Kimi-Audio",
                    attribution="MoonshotAI/Kimi-Audio",
                ),
                _make_paper_entry(
                    fig_id="PF-70",
                    filename="PF-70.svg",
                    tier=1,
                    fmt="svg",
                    width=1000,
                    height=600,
                    sha256_hex=sha_svg,
                    license_str="Apache-2.0",
                    license_source="LICENSE",
                    url="https://github.com/example/clean-svg",
                    attribution="Example SVG",
                ),
            ]
            manifest_path.write_text(json.dumps({"figures": good_figures}, indent=2), encoding="utf-8")
            rc_ok, out_ok, err_ok = _run_cli(
                audit_paper_figures.main, ["--strict", "--root", str(tmp_root)]
            )
            self.assertEqual(rc_ok, 0, msg=f"Valid paper figures rejected: {err_ok}\n{out_ok}")

            # Negative cases: CC BY-NC-ND, SPDX=NONE, AR > 2.60 Tier-1, Tier-2 in chapter, malicious SVG <script>.
            sha_nd, _ = _write_rgb_png(papers_dir / "PF-10.png", 1000, 600)
            sha_none, _ = _write_rgb_png(papers_dir / "PF-11.png", 1000, 600)
            sha_wide, _ = _write_rgb_png(papers_dir / "PF-12.png", 1400, 500)  # AR = 2.80 > 2.60
            sha_t2, _ = _write_rgb_png(papers_dir / "PF-13.png", 1000, 600)
            bad_svg = papers_dir / "PF-14.svg"
            bad_svg.write_text(
                '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 600">'
                "<script>alert(1)</script>"
                "</svg>\n",
                encoding="utf-8",
            )
            sha_bad_svg = hashlib.sha256(bad_svg.read_bytes()).hexdigest()

            (tmp_root / "chapters").mkdir()
            (tmp_root / "chapters" / "01_demo.md").write_text(
                "# Demo\n\n![Tier 2 leak](../figures/papers/PF-13.png)\n",
                encoding="utf-8",
            )

            bad_figures = list(good_figures) + [
                _make_paper_entry(
                    fig_id="PF-10",
                    filename="PF-10.png",
                    tier=1,
                    fmt="png",
                    width=1000,
                    height=600,
                    sha256_hex=sha_nd,
                    license_str="CC BY-NC-ND 4.0",
                ),
                _make_paper_entry(
                    fig_id="PF-11",
                    filename="PF-11.png",
                    tier=1,
                    fmt="png",
                    width=1000,
                    height=600,
                    sha256_hex=sha_none,
                    license_str="SPDX=NONE",
                ),
                _make_paper_entry(
                    fig_id="PF-12",
                    filename="PF-12.png",
                    tier=1,
                    fmt="png",
                    width=1400,
                    height=500,
                    sha256_hex=sha_wide,
                    license_str="Apache-2.0",
                ),
                _make_paper_entry(
                    fig_id="PF-13",
                    filename="PF-13.png",
                    tier=2,
                    fmt="png",
                    width=1000,
                    height=600,
                    sha256_hex=sha_t2,
                    license_str="Apache-2.0",
                ),
                _make_paper_entry(
                    fig_id="PF-14",
                    filename="PF-14.svg",
                    tier=1,
                    fmt="svg",
                    width=1000,
                    height=600,
                    sha256_hex=sha_bad_svg,
                    license_str="Apache-2.0",
                ),
            ]
            manifest_path.write_text(json.dumps({"figures": bad_figures}, indent=2), encoding="utf-8")
            rc_bad, out_bad, _ = _run_cli(
                audit_paper_figures.main, ["--strict", "--root", str(tmp_root), "--json"]
            )
            self.assertEqual(rc_bad, 1)
            errors = json.loads(out_bad)["errors"]
            joined = "\n".join(errors)
            self.assertIn("PF-10: forbidden license marker 'CC BY-NC-ND'", joined)
            self.assertIn("PF-11: forbidden license marker 'SPDX=NONE'", joined)
            self.assertIn("PF-12: aspect ratio 2.800", joined)
            self.assertIn("[tier2-guard] chapters/01_demo.md:3: Tier-2 figure PF-13", joined)
            self.assertIn("PF-14: forbidden <script> element", joined)


class TestAuditAudioRealBenchGuard(unittest.TestCase):
    def test_main_repo_passes(self) -> None:
        rc, out, err = _run_cli(audit_audio_real_bench.main, [])
        self.assertEqual(rc, 0, msg=f"audit_audio_real_bench failed: {err}\n{out}")
        self.assertIn("[OK]", out)

    def test_blocks_gain_drift_corrupt_magic_and_ldc_license(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            v2_path = tmp_root / "assets" / "audio" / "v2" / "MANIFEST_V2.json"
            v2_path.parent.mkdir(parents=True)
            v2_path.write_text(json.dumps({"clips": []}), encoding="utf-8")

            rb_dir = tmp_root / "assets" / "audio" / "real_bench"
            rb_dir.mkdir(parents=True)
            manifest_path = rb_dir / "MANIFEST_REAL.json"
            peaks_path = rb_dir / "audio_peaks_opus.json"

            # Step 1: Valid pair in same group_id passes cleanly.
            valid_bytes = _valid_ogg_opus_bytes()
            sha_valid = hashlib.sha256(valid_bytes).hexdigest()
            c1_rel = "assets/audio/real_bench/g1_a.ogg"
            c2_rel = "assets/audio/real_bench/g1_b.ogg"
            (tmp_root / c1_rel).write_bytes(valid_bytes)
            (tmp_root / c2_rel).write_bytes(valid_bytes)

            valid_peaks = {
                "num_bins": 160,
                "count": 2,
                "peaks": {
                    c1_rel: {"sha256": sha_valid, "peaks": [12] * 160},
                    c2_rel: {"sha256": sha_valid, "peaks": [24] * 160},
                },
            }
            valid_manifest = {
                "count": 2,
                "clips": [
                    {
                        "id": "rb_01",
                        "group_id": "grp_compare",
                        "path": c1_rel,
                        "license": "CC-BY-4.0",
                        "sha256": sha_valid,
                        "bytes": len(valid_bytes),
                        "export_gain": 0.5,
                    },
                    {
                        "id": "rb_02",
                        "group_id": "grp_compare",
                        "path": c2_rel,
                        "license": "CC0-1.0",
                        "sha256": sha_valid,
                        "bytes": len(valid_bytes),
                        "export_gain": 0.5,
                    },
                ],
            }
            manifest_path.write_text(json.dumps(valid_manifest, indent=2), encoding="utf-8")
            peaks_path.write_text(json.dumps(valid_peaks, indent=2), encoding="utf-8")
            rc_ok, out_ok, err_ok = _run_cli(
                audit_audio_real_bench.main, ["--root", str(tmp_root), "--json"]
            )
            self.assertEqual(rc_ok, 0, msg=f"Valid real_bench fixture failed: {err_ok}\n{out_ok}")
            self.assertTrue(json.loads(out_ok)["passed"])

            # Step 2: Inject export_gain drift (> 1e-6), corrupt OggS, missing OpusHead, and LDC license.
            bad_oggs_bytes = b"RIFF" + b"\x00" * 60
            bad_opus_bytes = b"OggS" + b"\x00" * 60  # OggS present, OpusHead missing
            c3_rel = "assets/audio/real_bench/bad_oggs.ogg"
            c4_rel = "assets/audio/real_bench/bad_opus.ogg"
            c5_rel = "assets/audio/real_bench/bad_ldc.ogg"
            (tmp_root / c3_rel).write_bytes(bad_oggs_bytes)
            (tmp_root / c4_rel).write_bytes(bad_opus_bytes)
            (tmp_root / c5_rel).write_bytes(valid_bytes)

            sha_c3 = hashlib.sha256(bad_oggs_bytes).hexdigest()
            sha_c4 = hashlib.sha256(bad_opus_bytes).hexdigest()

            bad_manifest = copy.deepcopy(valid_manifest)
            bad_manifest["clips"][1]["export_gain"] = 0.50001  # spread 1e-5 > 1e-6
            bad_manifest["clips"].extend(
                [
                    {
                        "id": "rb_bad_oggs",
                        "group_id": "grp_bad1",
                        "path": c3_rel,
                        "license": "CC-BY-4.0",
                        "sha256": sha_c3,
                        "bytes": len(bad_oggs_bytes),
                        "export_gain": 0.5,
                    },
                    {
                        "id": "rb_bad_opus",
                        "group_id": "grp_bad2",
                        "path": c4_rel,
                        "license": "CC-BY-4.0",
                        "sha256": sha_c4,
                        "bytes": len(bad_opus_bytes),
                        "export_gain": 0.5,
                    },
                    {
                        "id": "rb_bad_ldc",
                        "group_id": "grp_bad3",
                        "path": c5_rel,
                        "license": "LDC93S1 (Linguistic Data Consortium)",
                        "sha256": sha_valid,
                        "bytes": len(valid_bytes),
                        "export_gain": 0.5,
                    },
                ]
            )
            bad_manifest["count"] = len(bad_manifest["clips"])

            bad_peaks = copy.deepcopy(valid_peaks)
            bad_peaks["peaks"][c3_rel] = {"sha256": sha_c3, "peaks": [5] * 160}
            bad_peaks["peaks"][c4_rel] = {"sha256": sha_c4, "peaks": [5] * 160}
            bad_peaks["peaks"][c5_rel] = {"sha256": sha_valid, "peaks": [5] * 160}
            bad_peaks["count"] = len(bad_peaks["peaks"])

            manifest_path.write_text(json.dumps(bad_manifest, indent=2), encoding="utf-8")
            peaks_path.write_text(json.dumps(bad_peaks, indent=2), encoding="utf-8")

            rc_bad, out_bad, _ = _run_cli(
                audit_audio_real_bench.main, ["--root", str(tmp_root), "--json"]
            )
            self.assertEqual(rc_bad, 1)
            errors = json.loads(out_bad)["errors"]
            joined = "\n".join(errors)
            self.assertIn("shared export_gain violation", joined)
            self.assertIn("rb_bad_oggs: Ogg/Opus magic check failed: missing OggS magic", joined)
            self.assertIn("rb_bad_opus: Ogg/Opus magic check failed: missing OpusHead magic", joined)
            self.assertIn("rb_bad_ldc: license check failed: forbidden license marker 'LDC'", joined)


class TestDownloadPdfsGuard(unittest.TestCase):
    def test_main_repo_check_manifest_passes(self) -> None:
        rc, out, err = _run_cli(download_pdfs.main, ["--check-manifest"])
        self.assertEqual(rc, 0, msg=f"download_pdfs --check-manifest failed: {err}\n{out}")
        self.assertIn("[OK]", out)

    def test_local_mode_detects_sha256_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            dist_dir = tmp_root / "dist"
            dist_dir.mkdir()
            pdf_file = dist_dir / "sample.pdf"
            pdf_bytes = b"%PDF-1.7\n%%EOF\n"
            pdf_file.write_bytes(pdf_bytes)

            manifest_file = dist_dir / "PDF_MANIFEST.json"
            manifest_file.write_text(
                json.dumps(
                    {
                        "schema_version": "1.0",
                        "mode": "local",
                        "count": 1,
                        "volumes": [
                            {
                                "id": "zh-vol1",
                                "file": "sample.pdf",
                                "lang": "zh",
                                "volume": "vol1_core",
                                "bytes": len(pdf_bytes),
                                "sha256": "0" * 64,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            rc, _, err = _run_cli(
                download_pdfs.main,
                ["--root", str(tmp_root), "--check-manifest"],
            )
            self.assertEqual(rc, 1)
            self.assertIn("local SHA-256 mismatch", err)

    def test_release_url_and_dynamic_v3_nine_volume_shorthands(self) -> None:
        v3_vol_map = [
            ("vol0", "vol0_beginner_ramp"),
            ("vol1", "vol1_perception_asr"),
            ("vol2", "vol2_thinker_brain"),
            ("vol3", "vol3_duplex_agent_serving"),
            ("vol4", "vol4_training_rl_safety"),
            ("vol5", "vol5_datasets_benchmarks"),
            ("vol6", "vol6_electives_gen_spatial"),
            ("vol7", "vol7_workbook_appendices"),
            ("vol8", "vol8_handbooks_workshops"),
        ]
        fake_pdf = b"%PDF-1.7\n%v3-fixture\n%%EOF\n"
        fake_sha = hashlib.sha256(fake_pdf).hexdigest()
        fake_size = len(fake_pdf)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            dist_dir = tmp_root / "dist"
            dist_dir.mkdir()
            (tmp_root / "scripts").mkdir()
            shutil.copy2(ROOT / "scripts" / "book_manifest.json", tmp_root / "scripts" / "book_manifest.json")

            volumes_payload = []
            for short_key, full_vol in v3_vol_map:
                for lang in ("zh", "en"):
                    suffix = "" if lang == "zh" else "-en"
                    filename = f"omni-lm-tutorial{suffix}-{short_key}.pdf"
                    volumes_payload.append(
                        {
                            "id": f"{lang}-{short_key}",
                            "file": filename,
                            "path": f"dist/{filename}",
                            "lang": lang,
                            "volume": full_vol,
                            "role": "volume",
                            "bytes": fake_size,
                            "sha256": fake_sha,
                            "release_url": f"https://github.com/example/omni/releases/download/v3.0.0/{filename}",
                        }
                    )

            manifest_file = dist_dir / "PDF_MANIFEST.json"
            manifest_file.write_text(
                json.dumps(
                    {
                        "schema_version": "3.0",
                        "mode": "release-manifest",
                        "count": len(volumes_payload),
                        "volumes": volumes_payload,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

            # 1) release-manifest schema check accepts `release_url` without `url`/`download_url`.
            rc_chk, out_chk, err_chk = _run_cli(
                download_pdfs.main,
                ["--root", str(tmp_root), "--check-manifest"],
            )
            self.assertEqual(rc_chk, 0, msg=f"release_url manifest check failed: {err_chk}\n{out_chk}")
            self.assertIn("[OK]", out_chk)

            _, entries, schema_errors = download_pdfs.load_and_validate_manifest(
                manifest_file, dist_dir, check_local_files=False
            )
            self.assertEqual(schema_errors, [])
            self.assertEqual(len(entries), 18)
            for entry in entries:
                expected_url = f"https://github.com/example/omni/releases/download/v3.0.0/{entry['file']}"
                self.assertEqual(entry["url"], expected_url)

            # 2) Dynamic v3 nine-volume shorthands vol0..vol8 map to exact v3 volume keys.
            for short_key, full_vol in v3_vol_map:
                selected_zh, sel_errs = download_pdfs.select_entries(entries, lang="zh", vols=[short_key])
                self.assertEqual(sel_errs, [], msg=f"select_entries failed for {short_key}: {sel_errs}")
                self.assertEqual(len(selected_zh), 1, msg=f"Expected 1 zh match for {short_key}")
                self.assertEqual(selected_zh[0]["id"], f"zh-{short_key}")
                self.assertEqual(selected_zh[0]["volume"], full_vol)

                selected_both, sel_both_errs = download_pdfs.select_entries(entries, lang="both", vols=[short_key])
                self.assertEqual(sel_both_errs, [])
                self.assertEqual([e["id"] for e in selected_both], [f"zh-{short_key}", f"en-{short_key}"])

            # 3) End-to-end CLI `--vol vol0 --vol vol1` against verified local fixtures (offline, no network).
            for entry in volumes_payload:
                (dist_dir / entry["file"]).write_bytes(fake_pdf)
            manifest_file.write_text(
                json.dumps(
                    {
                        "schema_version": "3.0",
                        "mode": "local",
                        "count": len(volumes_payload),
                        "volumes": volumes_payload,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            rc_cli, out_cli, err_cli = _run_cli(
                download_pdfs.main,
                ["--root", str(tmp_root), "--lang", "zh", "--vol", "vol0", "--vol", "vol1"],
            )
            self.assertEqual(rc_cli, 0, msg=f"CLI --vol vol0 --vol vol1 failed: {err_cli}\n{out_cli}")
            self.assertIn("zh-vol0", out_cli)
            self.assertIn("zh-vol1", out_cli)


# ---------------------------------------------------------------------------
# 2. Style Lint & Equation Prefix Hard Guards
# ---------------------------------------------------------------------------


class TestStyleLintAndManifestV3Guards(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.manifest = manifest_utils.load_manifest()

    def _hard_rules(self, text: str, display_path: str, **kwargs) -> list[str]:
        rep = style_lint.lint_text(text, display_path, manifest=self.manifest, **kwargs)
        return [f.rule for f in rep.hard_fails]

    def test_audio_safety_bench_allowed_vs_bare_asb_blocked(self) -> None:
        ok_text = "# 评测\n\n我们在 AudioSafetyBench 公开音频安全评测集上核查模型拒识表现。\n"
        self.assertNotIn("retired_acronym", self._hard_rules(ok_text, "chapters/99_test.md"))

        bad_text = "# 评测\n\n我们在 ASB 评测集上复现基线得分，并记录误报率变化情况。\n"
        rep = style_lint.lint_text(bad_text, "chapters/99_test.md", manifest=self.manifest)
        asb_hits = [f for f in rep.hard_fails if f.rule == "retired_acronym" and f.detail == "ASB"]
        self.assertEqual(len(asb_hits), 1)

    def test_forbidden_zh_ml_terms_bare_blocked_and_quoted_or_code_exempt(self) -> None:
        expected_terms = (
            "词元",
            "分词器",
            "屋顶线",
            "预填充",
            "奖励黑客",
            "批大小",
            "反义采样",
            "曝光偏差",
        )
        self.assertEqual(style_lint.FORBIDDEN_ZH_ML_TERMS, expected_terms)

        for term in expected_terms:
            bare_text = f"# 术语测试\n\n此处裸用{term}会破坏中文技术表达一致性，应改为规范术语。\n"
            rules = self._hard_rules(bare_text, "chapters/99_test.md")
            self.assertIn("forbidden_zh_term", rules, msg=f"Bare term {term!r} was not blocked")

        exempt_text = (
            "# 术语规范说明\n\n"
            "本文避免使用“词元”、\"分词器\"、‘屋顶线’、`预填充`、`奖励黑客`、`批大小`、"
            "「反义采样」与『曝光偏差』等直译词，改用 token、tokenizer、Roofline 等标准写法。\n\n"
            "```text\n"
            "词元 分词器 屋顶线 预填充 奖励黑客 批大小 反义采样 曝光偏差\n"
            "```\n"
        )
        self.assertNotIn("forbidden_zh_term", self._hard_rules(exempt_text, "chapters/99_test.md"))

    def test_fragment_outline_wall_blocked(self) -> None:
        # 4 consecutive ultra-short Chinese pseudo-paragraphs (< 60 chars).
        short_paras = (
            "# 章节标题\n\n"
            "第一条短句说明输入通道配置。\n\n"
            "第二条短句说明帧率切分方式。\n\n"
            "第三条短句说明主干隐藏维度。\n\n"
            "第四条短句说明流式输出缓存。\n"
        )
        self.assertIn("fragment_outline_wall", self._hard_rules(short_paras, "chapters/99_test.md"))

        # 5 consecutive short verbless bullets (<= 28 chars, no terminal punctuation).
        short_bullets = (
            "# 章节标题\n\n"
            "- 音频编码器前端\n"
            "- 梅尔频谱投影层\n"
            "- 因果卷积下采样\n"
            "- 残差向量量化器\n"
            "- 波形神经声码器\n"
        )
        self.assertIn("fragment_outline_wall", self._hard_rules(short_bullets, "chapters/99_test.md"))

        # Well-formed prose paragraph must pass cleanly.
        normal_para = (
            "# 章节标题\n\n"
            "本节围绕流式语音编码器的帧移、感受野与缓存开销展开，先给出离散采样到梅尔特征的物理映射，"
            "再通过一组可手算的数值算例核对每一帧的前瞻延迟与显存占用边界，帮助初学者建立清晰直觉。\n"
        )
        self.assertNotIn("fragment_outline_wall", self._hard_rules(normal_para, "chapters/99_test.md"))

    def test_hardcoded_pdf_page_count_blocked_in_compiled_docs(self) -> None:
        zh_bad = "# 导读\n\n本册共 449 页，涵盖全模态底层原理与实时流式系统工程实现。\n"
        self.assertIn("hardcoded_pdf_page_count", self._hard_rules(zh_bad, "chapters/00_overview.md"))

        en_bad = "# Guide\n\nThis volume totals 449 pages across speech tokenization and full-duplex serving.\n"
        self.assertIn(
            "hardcoded_pdf_page_count",
            self._hard_rules(en_bad, "chapters_en/00_overview.md", english=True),
        )

        # Non-PDF-compiled README is exempt.
        self.assertNotIn("hardcoded_pdf_page_count", self._hard_rules(zh_bad, "README.md"))

    def test_table_bare_pipe_blocked_while_math_pipes_allowed(self) -> None:
        ok_table = (
            "# 表格\n\n"
            "| 符号 | 绝对值 | 条件概率 |\n"
            "| --- | --- | --- |\n"
            "| 示例 | $|x|$ | $P(y|x)$ |\n"
        )
        self.assertNotIn("table_bare_pipe", self._hard_rules(ok_table, "chapters/99_test.md"))

        bad_table = (
            "# 表格\n\n"
            "| 符号 | 含义 | 备注 |\n"
            "| --- | --- | --- |\n"
            "| 示例 | 左项 | 右项 | 溢出列 |\n"
        )
        self.assertIn("table_bare_pipe", self._hard_rules(bad_table, "chapters/99_test.md"))

    def test_exercise_tag_namespace_isolation_under_v3_checks(self) -> None:
        v4_active = bool(getattr(manifest_utils, "is_v4_active", lambda: False)())
        bad_ex = "# 第 1 章习题册\n\n$$x_t = a x_{t-1} \\tag{1-1}$$\n"
        good_ex = "# 第 1 章习题册\n\n$$x_t = a x_{t-1} \\tag{S1-1}$$\n"
        if v4_active:
            oob_ex = "# 第 66 章越界习题\n\n$$x_t = a x_{t-1} \\tag{S66-1}$$\n"
            oob_path = "exercises/ex66_bad.md"
        else:
            oob_ex = "# 第 39 章越界习题\n\n$$x_t = a x_{t-1} \\tag{S39-1}$$\n"
            oob_path = "exercises/ex39_bad.md"

        self.assertIn(
            "exercise_tag_namespace",
            self._hard_rules(bad_ex, "exercises/ex01_foundations.md", v3_checks=True),
        )
        self.assertNotIn(
            "exercise_tag_namespace",
            self._hard_rules(good_ex, "exercises/ex01_foundations.md", v3_checks=True),
        )
        self.assertIn(
            "exercise_tag_namespace",
            self._hard_rules(oob_ex, oob_path, v3_checks=True),
        )

        # Verify CLI --v3-checks flag end-to-end on isolated temporary exercise files.
        with tempfile.TemporaryDirectory() as tmp:
            ex_dir = Path(tmp) / "exercises"
            ex_dir.mkdir()
            bad_path = ex_dir / "ex01_bad.md"
            good_path = ex_dir / "ex01_good.md"
            bad_path.write_text(bad_ex, encoding="utf-8")
            good_path.write_text(good_ex, encoding="utf-8")

            rc_bad, out_bad, _ = _run_cli(style_lint.main, ["--v3-checks", str(bad_path)])
            self.assertEqual(rc_bad, 1)
            self.assertIn("exercise_tag_namespace", out_bad)

            rc_good, out_good, err_good = _run_cli(style_lint.main, ["--v3-checks", str(good_path)])
            self.assertEqual(rc_good, 0, msg=f"{err_good}\n{out_good}")

    def test_antipattern_18_heading_guards(self) -> None:
        bad_md = (
            "# 章节\n\n"
            "## 编码器 & 解码器对齐\n\n"
            "## 2026 实时流式语音架构\n\n"
            "## 理解 `\\alpha` 步长系数\n\n"
            "1. 第一步准备输入音频波形。\n"
            "  - 错误的两空格嵌套子项。\n"
        )
        rules = self._hard_rules(bad_md, "chapters/99_v3_chapter.md", v3_checks=True)
        self.assertIn("heading_bare_ampersand", rules)
        self.assertIn("heading_hard_year", rules)
        self.assertIn("heading_backtick_tex", rules)
        self.assertIn("ordered_list_indent_2sp", rules)

        clean_md = (
            "# 章节\n\n"
            "## 编码器与解码器对齐\n\n"
            "## 实时流式语音架构\n\n"
            "## 理解步长系数 $\\alpha$\n\n"
            "1. 第一步准备输入音频波形。\n"
            "    - 正确的四空格嵌套子项。\n"
        )
        clean_rules = self._hard_rules(clean_md, "chapters/99_v3_chapter.md", v3_checks=True)
        for forbidden in (
            "heading_bare_ampersand",
            "heading_hard_year",
            "heading_backtick_tex",
            "ordered_list_indent_2sp",
        ):
            self.assertNotIn(forbidden, clean_rules)

    def test_v3_equation_prefix_regex_exact_90_namespaces(self) -> None:
        v4_active = bool(getattr(manifest_utils, "is_v4_active", lambda: False)())

        # Always keep the legacy v3 exact-90 contract verified with zero weakening.
        v3_pat = manifest_utils.v3_equation_prefix_regex()
        vol0 = ["0", "0a", "0b", "0c"]
        appendices = ["A", "B", "C"]
        handbooks = [f"H{i}" for i in range(0, 8)]

        v3_valid_90 = (
            vol0
            + [str(i) for i in range(1, 38)]
            + appendices
            + [f"S{i}" for i in range(1, 39)]
            + handbooks
        )
        self.assertEqual(len(v3_valid_90), 90)
        self.assertEqual(len(set(v3_valid_90)), 90)
        for prefix in v3_valid_90:
            self.assertIsNotNone(v3_pat.fullmatch(prefix), msg=f"Expected valid v3 prefix {prefix!r} to match")
        for tag in ("0a-1", "37-9", "A-1", "C-12", "S1-1", "S38-4", "H0-1", "H7-3"):
            prefix = tag.split("-", 1)[0]
            self.assertIsNotNone(v3_pat.fullmatch(prefix), msg=f"v3 tag prefix {prefix!r} ({tag}) should pass")
        for bad_tag in ("38-1", "39-2", "0d-1", "00-1", "01-1", "D-1", "S0-1", "S39-1", "H8-1", "E1-1"):
            prefix = bad_tag.split("-", 1)[0]
            self.assertIsNone(v3_pat.fullmatch(prefix), msg=f"Out-of-bounds v3 prefix {prefix!r} ({bad_tag}) should fail")

        if v4_active:
            active_fn = getattr(manifest_utils, "active_equation_prefix_regex", manifest_utils.v3_equation_prefix_regex)
            pat = active_fn(self.manifest)

            # v4.0 12-volume mutually exclusive equation prefix grammar (143 namespaces):
            # Vol.0: 0, 0a..0c (4) | Ch01-63: 1..63 (63) | AppA-C: A, B, C (3) |
            # Vol.9-10 exercises: S0..S63 (64) | Capstones: CAP (1) | Vol.11 handbooks: H0..H7 (8) => 143.
            valid_143 = (
                vol0
                + [str(i) for i in range(1, 64)]
                + appendices
                + [f"S{i}" for i in range(0, 64)]
                + ["CAP"]
                + handbooks
            )
            self.assertEqual(len(valid_143), 143)
            self.assertEqual(len(set(valid_143)), 143)
            for prefix in valid_143:
                self.assertIsNotNone(pat.fullmatch(prefix), msg=f"Expected valid v4 prefix {prefix!r} to match")

            # Every authored chapter eq_prefix in book_manifest.json must match.
            for ch in manifest_utils.authored_chapters(self.manifest):
                eq_pfx = ch.get("eq_prefix")
                if isinstance(eq_pfx, str) and eq_pfx.strip():
                    self.assertIsNotNone(
                        pat.fullmatch(eq_pfx.strip()),
                        msg=f"Manifest eq_prefix {eq_pfx!r} ({ch.get('id')}) failed v4 regex",
                    )

            for tag in ("0a-1", "63-9", "A-1", "C-12", "S0-1", "S63-4", "CAP-1", "H0-1", "H7-3"):
                prefix = tag.split("-", 1)[0]
                self.assertIsNotNone(pat.fullmatch(prefix), msg=f"v4 tag prefix {prefix!r} ({tag}) should pass")

            for bad_tag in ("64-1", "65-2", "0d-1", "00-1", "01-1", "D-1", "S64-1", "S65-1", "H8-1", "E1-1"):
                prefix = bad_tag.split("-", 1)[0]
                self.assertIsNone(pat.fullmatch(prefix), msg=f"Out-of-bounds v4 prefix {prefix!r} ({bad_tag}) should fail")


# ---------------------------------------------------------------------------
# 3. Shared Paper-Figure Lookahead Protection & Dynamic Volume Frontend
# ---------------------------------------------------------------------------


class TestSharedPaperFiguresAndFrontendContracts(unittest.TestCase):
    def test_build_pdf_en_and_quality_check_en_negative_lookahead(self) -> None:
        html_in = (
            '<figure><img src="../figures/papers/PF-01.png" alt="PF-01"></figure>\n'
            '<figure><img src="../figures/papers/PF-70.svg" alt="PF-70"></figure>\n'
            '<figure><img src="../figures/fig01.png" alt="fig01"></figure>\n'
            '<figure><img src="../figures/svg/svg01_demo.svg" alt="svg01"></figure>\n'
        )
        html_out = build_pdf_en.rewrite_en_figure_srcs(html_in)
        self.assertIn('src="../figures/papers/PF-01.png"', html_out)
        self.assertIn('src="../figures/papers/PF-70.svg"', html_out)
        self.assertNotIn("../figures_en/papers/", html_out)
        self.assertIn('src="../figures_en/fig01.png"', html_out)
        self.assertIn('src="../figures_en/svg/svg01_demo.svg"', html_out)
        self.assertNotIn('src="../figures/fig01.png"', html_out)

        # Also verify rewrite_en_figure_path helper directly.
        self.assertEqual(
            build_pdf_en.rewrite_en_figure_path("../figures/papers/PF-01.png"),
            "../figures/papers/PF-01.png",
        )
        self.assertEqual(
            build_pdf_en.rewrite_en_figure_path("../figures/papers/PF-70.svg"),
            "../figures/papers/PF-70.svg",
        )
        self.assertEqual(
            build_pdf_en.rewrite_en_figure_path("../figures/fig01.png"),
            "../figures_en/fig01.png",
        )

        # quality_check_en negative lookahead regexes.
        self.assertIsNone(quality_check_en.UNCONVERTED_ZH_FIG_PATH_RE.search("![](../figures/papers/PF-01.png)"))
        self.assertIsNone(quality_check_en.UNCONVERTED_ZH_FIG_PATH_RE.search("![](../figures/papers/PF-70.svg)"))
        self.assertIsNotNone(quality_check_en.UNCONVERTED_ZH_FIG_PATH_RE.search("![](../figures/fig01.png)"))

        self.assertIsNone(
            quality_check_en.UNCONVERTED_HB_ZH_FIG_PATH_RE.search("![](../../../../figures/papers/PF-01.png)")
        )
        self.assertIsNone(
            quality_check_en.UNCONVERTED_HB_ZH_FIG_PATH_RE.search("![](../../../../figures/papers/PF-70.svg)")
        )
        self.assertIsNotNone(
            quality_check_en.UNCONVERTED_HB_ZH_FIG_PATH_RE.search("![](../../../../figures/fig01.png)")
        )

    def test_architectures_app_source_and_node_runtime_contracts(self) -> None:
        v4_active = bool(getattr(manifest_utils, "is_v4_active", lambda: False)())

        js_path = ROOT / "scripts" / "site_assets" / "architectures_app.js"
        glossary_js_path = ROOT / "scripts" / "site_assets" / "glossary_app.js"
        src = js_path.read_text(encoding="utf-8")
        glossary_src = glossary_js_path.read_text(encoding="utf-8")

        # Source-level invariants: dynamic vol0..vol8 (v3) / vol0..vol11 (v4), ⚠️SA white plate, zero static aria-modal.
        vol_pat = (
            r"s\.match\(/[^\n]*(?:1\[01\]|\\d\{1,2\}|\\d\+)"
            if v4_active
            else r"s\.match\(/[^\n]*(?:\(\[0-8\]\)|1\[01\]|\\d\{1,2\}|\\d\+)"
        )
        self.assertRegex(
            src,
            vol_pat,
            msg="architectures_app.js normalizeVolume must support dynamic vol0..vol11 when v4 is active",
        )
        self.assertRegex(
            glossary_src,
            vol_pat,
            msg="glossary_app.js normalizeVolumeKey must support dynamic vol0..vol11 when v4 is active",
        )
        max_vol = 11 if v4_active else 8
        self.assertIn(".arch-paper-plate--sa", src)
        self.assertIn("background:#FFFFFF !important;filter:none !important;", src)
        self.assertNotIn('aria-modal="true"', src)

        node_bin = shutil.which("node")
        if not node_bin:
            self.skipTest("node runtime unavailable")

        js_script = r"""
const assert = require("assert");
const app = require(process.argv[1]);
const glossary = require(process.argv[2]);
const maxVol = Number(process.argv[3]);

// 1. Dynamic vol0..vol{maxVol} normalization & filtering (9 volumes in v3, 12 volumes in v4)
for (let i = 0; i <= maxVol; i++) {
  const padded = String(i).padStart(2, "0");
  assert.strictEqual(app.normalizeVolume("vol" + i), "vol" + i);
  assert.strictEqual(app.normalizeVolume("Vol." + i), "vol" + i);
  assert.strictEqual(app.normalizeVolume("卷" + i), "vol" + i);
  assert.strictEqual(app.normalizeVolume("vol" + padded + "_demo"), "vol" + i);
  assert.strictEqual(glossary.normalizeVolumeKey("vol" + i), "vol" + i);
  assert.strictEqual(glossary.normalizeVolumeKey("Vol." + i), "vol" + i);
  assert.strictEqual(glossary.normalizeVolumeKey("卷" + i), "vol" + i);
  assert.strictEqual(glossary.normalizeVolumeKey("vol" + padded + "_demo"), "vol" + i);
}
assert.strictEqual(glossary.normalizeVolumeKey("vol" + (maxVol + 1)), "");

const exhibits = [];
for (let i = 0; i <= maxVol; i++) {
  exhibits.push({
    id: "arch-" + i,
    code: "ARCH-" + i,
    kind: "arch",
    asset: "figures/svg/svg_arch_" + i + ".svg",
    category: "core",
    volume: "vol" + i,
    title: "System Vol." + i,
    summary: "Summary " + i,
    systems: ["Sys" + i],
    compare_slots: { input: "in", rate: "12.5 Hz", backbone: "LM", output: "wav", boundary: "b" }
  });
}
for (let i = 0; i <= maxVol; i++) {
  const hits = app.filterExhibits(exhibits, { volume: "Vol." + i }, []);
  assert.strictEqual(hits.length, 1);
  assert.strictEqual(hits[0].volume, "vol" + i);
}

// 2. Minimal zero-dependency DOM stub to test renderMuseum dynamic buttons, ⚠️SA plate & aria-modal lifecycle
function makeClassList(el) {
  const set = new Set();
  const sync = () => { el._className = Array.from(set).join(" "); };
  return {
    add(...cls) { cls.filter(Boolean).forEach((c) => set.add(c)); sync(); },
    remove(...cls) { cls.forEach((c) => set.delete(c)); sync(); },
    toggle(c, force) {
      if (force === undefined) {
        if (set.has(c)) set.delete(c); else set.add(c);
      } else if (force) set.add(c); else set.delete(c);
      sync();
    },
    contains(c) { return set.has(c); },
    _setFromString(str) {
      set.clear();
      String(str || "").split(/\s+/).filter(Boolean).forEach((c) => set.add(c));
      sync();
    }
  };
}

function makeEl(tag, doc) {
  const el = {
    tagName: String(tag).toUpperCase(),
    ownerDocument: doc,
    parentNode: null,
    children: [],
    attrs: Object.create(null),
    style: {},
    dataset: {},
    hidden: false,
    _className: "",
    textContent: "",
    value: "",
    listeners: Object.create(null),
    get firstChild() { return this.children[0] || null; },
    get className() { return this._className; },
    set className(v) { this.classList._setFromString(v); },
    appendChild(child) {
      if (child.parentNode) child.parentNode.removeChild(child);
      child.parentNode = this;
      this.children.push(child);
      return child;
    },
    removeChild(child) {
      const idx = this.children.indexOf(child);
      if (idx !== -1) this.children.splice(idx, 1);
      child.parentNode = null;
      return child;
    },
    setAttribute(k, v) { this.attrs[k] = String(v); },
    getAttribute(k) { return Object.prototype.hasOwnProperty.call(this.attrs, k) ? this.attrs[k] : null; },
    hasAttribute(k) { return Object.prototype.hasOwnProperty.call(this.attrs, k); },
    removeAttribute(k) { delete this.attrs[k]; },
    addEventListener(ev, fn) { (this.listeners[ev] = this.listeners[ev] || []).push(fn); },
    removeEventListener() {},
    focus() {}
  };
  el.classList = makeClassList(el);
  return el;
}

const doc = {
  defaultView: null,
  activeElement: null,
  listeners: Object.create(null),
  createElement(tag) { return makeEl(tag, doc); },
  createTextNode(txt) { return { nodeType: 3, textContent: String(txt), parentNode: null }; },
  getElementById(id) {
    let found = null;
    (function walk(node) {
      if (!node || found) return;
      if (node.id === id) { found = node; return; }
      (node.children || []).forEach(walk);
    })(doc.documentElement);
    return found;
  },
  addEventListener(ev, fn) { (this.listeners[ev] = this.listeners[ev] || []).push(fn); },
  removeEventListener() {}
};
doc.documentElement = makeEl("html", doc);
doc.documentElement.lang = "en";
doc.head = makeEl("head", doc);
doc.body = makeEl("body", doc);
doc.documentElement.appendChild(doc.head);
doc.documentElement.appendChild(doc.body);
const rootEl = makeEl("div", doc);
doc.body.appendChild(rootEl);

const mockData = {
  lang: "en",
  categories: [{ id: "core", label: "Core" }],
  exhibits: exhibits,
  paper_figures: [
    {
      pf_id: "PF-01",
      volume: "vol4",
      title_en: "Paper Figure SA",
      asset: "figures/papers/PF-01.png",
      license_spdx: "CC-BY-SA-4.0",
      license_badge: "sa",
      attribution_text: "Authors (CC BY-SA 4.0)"
    }
  ],
  config_specimens: [
    { id: "cfg-a", name_en: "Model A", fields: { hidden_size: "1024" } },
    { id: "cfg-b", name_en: "Model B", fields: { hidden_size: "2048" } }
  ]
};

const inst = app.renderMuseum(rootEl, mockData, { lang: "en" });

function findAll(node, pred, out = []) {
  if (!node) return out;
  if (pred(node)) out.push(node);
  (node.children || []).forEach((c) => findAll(c, pred, out));
  return out;
}

// Verify Vol.0..Vol.{maxVol} dynamic volume buttons rendered
const volButtons = findAll(rootEl, (n) => n.classList && n.classList.contains("arch-vol-btn") && n.hasAttribute("data-vol"));
const volKeys = volButtons.map((b) => b.getAttribute("data-vol"));
const volTexts = volButtons.map((b) => b.textContent);
const expectedVolKeys = [""];
for (let i = 0; i <= maxVol; i++) expectedVolKeys.push("vol" + i);
assert.deepStrictEqual(volKeys, expectedVolKeys);
for (let i = 0; i <= maxVol; i++) {
  assert.ok(volTexts.some((t) => t.startsWith("Vol." + i + " (")), "Missing button label for Vol." + i);
}

// Verify ⚠️SA white-plate class applied on card thumbnail
const saPlates = findAll(rootEl, (n) => n.classList && n.classList.contains("arch-paper-plate--sa"));
assert.strictEqual(saPlates.length, 1);

// Verify zero static aria-modal="true" on all dialogs in closed initial state
const dialogs = findAll(doc.body, (n) => n.getAttribute && n.getAttribute("role") === "dialog");
assert.strictEqual(dialogs.length, 3);
for (const d of dialogs) {
  assert.strictEqual(d.hidden, true);
  assert.strictEqual(d.getAttribute("aria-modal"), null);
  assert.strictEqual(d.getAttribute("aria-hidden"), "true");
}

// Verify dynamic aria-modal & ⚠️SA plate lifecycle on lightbox open -> close
inst.openLightbox("pf-01");
const lb = dialogs.find((d) => d.classList.contains("arch-lb-backdrop"));
const lbWrap = findAll(lb, (n) => n.classList && n.classList.contains("arch-lb-media-wrap"))[0];
assert.strictEqual(lb.hidden, false);
assert.strictEqual(lb.getAttribute("aria-modal"), "true");
assert.strictEqual(lbWrap.classList.contains("arch-paper-plate--sa"), true);
inst.closeLightbox();
assert.strictEqual(lb.hidden, true);
assert.strictEqual(lb.getAttribute("aria-modal"), null);
assert.strictEqual(lb.getAttribute("aria-hidden"), "true");
assert.strictEqual(lbWrap.classList.contains("arch-paper-plate--sa"), false);

// Verify dynamic aria-modal lifecycle on compare & config drawers
inst.toggleCompare("arch-0");
inst.openCompare();
const cmp = dialogs.find((d) => d.classList.contains("arch-modal-backdrop") && !d.classList.contains("arch-cfg-backdrop"));
assert.strictEqual(cmp.getAttribute("aria-modal"), "true");
inst.closeCompare();
assert.strictEqual(cmp.getAttribute("aria-modal"), null);

inst.openConfigDrawer("cfg-a", "cfg-b");
const cfg = dialogs.find((d) => d.classList.contains("arch-cfg-backdrop"));
assert.strictEqual(cfg.getAttribute("aria-modal"), "true");
inst.closeConfigDrawer();
assert.strictEqual(cfg.getAttribute("aria-modal"), null);

inst.destroy();
console.log("NODE_ARCH_CONTRACTS_OK");
"""
        proc = subprocess.run(
            [node_bin, "-e", js_script, str(js_path), str(glossary_js_path), str(max_vol)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            msg=f"Node architectures_app.js contract check failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn("NODE_ARCH_CONTRACTS_OK", proc.stdout)

    def test_site_search_modal_aria_modal_is_dynamic_not_static(self) -> None:
        def _extract_js_function(source: str, fn_name: str) -> str:
            m = re.search(rf"\bfunction\s+{re.escape(fn_name)}\s*\([^)]*\)\s*\{{", source)
            self.assertIsNotNone(m, msg=f"Missing function {fn_name}() in rendered site_search.js")
            start = m.start()
            brace_idx = source.find("{", m.start())
            depth = 0
            for idx in range(brace_idx, len(source)):
                ch = source[idx]
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        return source[start : idx + 1]
            self.fail(f"Unclosed braces for function {fn_name}()")

        set_aria_modal_true_re = re.compile(
            r"""setAttribute\(\s*["']aria-modal["']\s*,\s*["']true["']\s*\)"""
        )
        remove_aria_modal_re = re.compile(
            r"""removeAttribute\(\s*["']aria-modal["']\s*\)"""
        )

        for english in (False, True):
            js_src = site_search.render_client_search_js(english=english)
            ensure_body = _extract_js_function(js_src, "ensureDom")
            open_body = _extract_js_function(js_src, "openDialog")
            close_body = _extract_js_function(js_src, "closeDialog")

            self.assertIsNone(
                set_aria_modal_true_re.search(ensure_body),
                msg=f"ensureDom() (english={english}) must not set static aria-modal='true' on initial hidden dialog",
            )
            self.assertNotIn(
                'aria-modal="true"',
                ensure_body,
                msg=f"ensureDom() (english={english}) must not contain static aria-modal='true'",
            )
            self.assertIsNotNone(
                set_aria_modal_true_re.search(open_body),
                msg=f"openDialog() (english={english}) must dynamically set aria-modal='true'",
            )
            self.assertIsNotNone(
                remove_aria_modal_re.search(close_body),
                msg=f"closeDialog() (english={english}) must dynamically remove aria-modal on close",
            )

        node_bin = shutil.which("node")
        if not node_bin:
            return

        zh_js = site_search.render_client_search_js(english=False)
        node_driver = r"""
const assert = require("assert");
const fs = require("fs");
const vm = require("vm");

const jsCode = fs.readFileSync(0, "utf8");

function makeClassList(el) {
  const set = new Set();
  const sync = () => { el._className = Array.from(set).join(" "); };
  return {
    add(...cls) { cls.filter(Boolean).forEach((c) => set.add(c)); sync(); },
    remove(...cls) { cls.forEach((c) => set.delete(c)); sync(); },
    toggle(c, force) {
      if (force === undefined) {
        if (set.has(c)) set.delete(c); else set.add(c);
      } else if (force) set.add(c); else set.delete(c);
      sync();
    },
    contains(c) { return set.has(c); },
    _setFromString(str) {
      set.clear();
      String(str || "").split(/\s+/).filter(Boolean).forEach((c) => set.add(c));
      sync();
    }
  };
}

function makeEl(tag, doc) {
  const el = {
    tagName: String(tag).toUpperCase(),
    ownerDocument: doc,
    parentNode: null,
    children: [],
    attrs: Object.create(null),
    style: {},
    hidden: false,
    _className: "",
    textContent: "",
    value: "",
    focused: 0,
    listeners: Object.create(null),
    get firstChild() { return this.children[0] || null; },
    get className() { return this._className; },
    set className(v) { this.classList._setFromString(v); },
    appendChild(child) {
      if (child.parentNode) child.parentNode.removeChild(child);
      child.parentNode = this;
      this.children.push(child);
      return child;
    },
    removeChild(child) {
      const idx = this.children.indexOf(child);
      if (idx !== -1) this.children.splice(idx, 1);
      child.parentNode = null;
      return child;
    },
    setAttribute(k, v) { this.attrs[k] = String(v); },
    getAttribute(k) { return Object.prototype.hasOwnProperty.call(this.attrs, k) ? this.attrs[k] : null; },
    hasAttribute(k) { return Object.prototype.hasOwnProperty.call(this.attrs, k); },
    removeAttribute(k) { delete this.attrs[k]; },
    addEventListener(ev, fn) { (this.listeners[ev] = this.listeners[ev] || []).push(fn); },
    removeEventListener() {},
    closest(sel) {
      if (sel === "[data-open-omni-search]" && this.hasAttribute("data-open-omni-search")) return this;
      return null;
    },
    querySelectorAll() { return []; },
    focus() { this.focused += 1; doc.activeElement = this; }
  };
  el.classList = makeClassList(el);
  return el;
}

function findAll(node, pred, out = []) {
  if (!node) return out;
  if (pred(node)) out.push(node);
  (node.children || []).forEach((c) => findAll(c, pred, out));
  return out;
}

const doc = {
  readyState: "complete",
  activeElement: null,
  listeners: Object.create(null),
  createElement(tag) { return makeEl(tag, doc); },
  createTextNode(txt) { return { nodeType: 3, textContent: String(txt), parentNode: null }; },
  getElementsByTagName() { return []; },
  getElementById() { return null; },
  addEventListener(ev, fn) { (this.listeners[ev] = this.listeners[ev] || []).push(fn); },
  removeEventListener() {}
};
doc.documentElement = makeEl("html", doc);
doc.head = makeEl("head", doc);
doc.body = makeEl("body", doc);
doc.documentElement.appendChild(doc.head);
doc.documentElement.appendChild(doc.body);

const triggerBtn = makeEl("button", doc);
triggerBtn.setAttribute("data-open-omni-search", "");
doc.body.appendChild(triggerBtn);

const sandbox = {
  document: doc,
  location: { href: "http://127.0.0.1/index.html", search: "", hash: "" },
  OMNI_SITE_SEARCH_INDEX: { entries: [] },
  URL,
  URLSearchParams,
  Promise,
  setTimeout,
  clearTimeout
};
sandbox.window = sandbox;
sandbox.globalThis = sandbox;

vm.runInNewContext(jsCode, sandbox);

// Open search modal via trigger click
for (const fn of (doc.listeners.click || [])) {
  fn({ target: triggerBtn, preventDefault() {} });
}

const backdrop = findAll(doc.body, (n) => n.classList && n.classList.contains("omni-search-backdrop"))[0];
const dialog = findAll(doc.body, (n) => n.classList && n.classList.contains("omni-search-dialog"))[0];
const closeBtn = findAll(doc.body, (n) => n.classList && n.classList.contains("omni-search-close"))[0];
assert.ok(backdrop && dialog && closeBtn, "Search modal DOM not created on open");
assert.strictEqual(backdrop.hidden, false);
assert.strictEqual(
  dialog.getAttribute("aria-modal") === "true" || backdrop.getAttribute("aria-modal") === "true",
  true,
  "Search modal must set aria-modal='true' while open"
);

// Close search modal via close button
for (const fn of (closeBtn.listeners.click || [])) {
  fn({ target: closeBtn, preventDefault() {} });
}

assert.strictEqual(backdrop.hidden, true);
assert.strictEqual(dialog.getAttribute("aria-modal"), null, "Closed search dialog must not retain aria-modal");
assert.strictEqual(backdrop.getAttribute("aria-modal"), null, "Closed search backdrop must not retain aria-modal");
assert.ok(triggerBtn.focused >= 1, "Closing search modal must restore focus to trigger");
console.log("NODE_SITE_SEARCH_ARIA_MODAL_OK");
"""
        proc = subprocess.run(
            [node_bin, "-e", node_driver],
            input=zh_js,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            msg=f"Node site_search.js aria-modal contract check failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn("NODE_SITE_SEARCH_ARIA_MODAL_OK", proc.stdout)


if __name__ == "__main__":
    unittest.main()
