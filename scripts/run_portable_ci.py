#!/usr/bin/env python3
"""Cross-platform portable CI entrypoint for omni-language-model-tutorial."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from codes.chapters.ch00.io_contracts import strict_json_loads
from scripts.manifest_utils import load_manifest, quality_floors

EXPECTED_EXPERIMENT_SCRIPTS = 19
EXPECTED_APPENDIX_SCRIPTS = 3
EXPECTED_AUDIO_GENERATORS = 18

STYLE_LINT_ZH_TARGETS = [
    "chapters",
    "codes/chapters/ch00/research",
    "codes/chapters/ch00/COVERAGE.md",
    "codes/chapters/ch00/THIRD_PARTY.md",
    "README.md",
    "scripts/README.md",
    "codes/chapters/README.md",
    "codes/chapters/ch00/upstream/README.md",
]
STYLE_LINT_EN_TARGETS = [
    "chapters_en",
    "codes/chapters/ch00/research_en",
    "codes/chapters/ch00/COVERAGE_EN.md",
    "codes/chapters/ch00/THIRD_PARTY_EN.md",
    "README_EN.md",
    "scripts/README_EN.md",
    "codes/chapters/README_EN.md",
    "codes/chapters/ch00/upstream/README_EN.md",
]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Cross-platform portable CI entrypoint for omni-language-model-tutorial."
    )
    parser.add_argument(
        "--fail-on-soft-style",
        action="store_true",
        help="Forward --fail-on-soft to style_lint.py to enforce zero soft editorial warnings.",
    )
    return parser


def run_step(label: str, cmd: list[str]) -> None:
    t0 = time.monotonic()
    print(f"\n>>> [{label}] {' '.join(cmd)}")
    res = subprocess.run(cmd, cwd=ROOT)
    dt = time.monotonic() - t0
    if res.returncode != 0:
        raise SystemExit(f"CI step failed ({res.returncode}): {label}")
    print(f"<<< [{label}] OK ({dt:.2f}s)")


def run_lockfile_verify(py: str) -> None:
    label = "Upstream Lockfile Verify"
    cmd = [py, "codes/chapters/ch00/upstream/fetch_upstreams.py", "--verify", "--report"]
    t0 = time.monotonic()
    print(f"\n>>> [{label}] {' '.join(cmd)}")
    res = subprocess.run(
        cmd,
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    dt = time.monotonic() - t0
    if res.returncode != 0:
        if res.stderr:
            print(res.stderr, file=sys.stderr)
        if res.stdout:
            print(res.stdout[:1000], file=sys.stderr)
        raise SystemExit(f"CI step failed ({res.returncode}): {label}")
    payload = strict_json_loads(res.stdout)
    summary = payload.get("summary", {})
    total = int(summary.get("total_repositories", 0))
    pinned = int(summary.get("pinned", 0))
    enabled = int(summary.get("fetch_enabled", 0))
    unverified = int(summary.get("unverified_upstream", 0))
    min_pinned = quality_floors(load_manifest())["min_lockfile_pinned"]
    if (
        not payload.get("lockfile_valid")
        or unverified != 0
        or total <= 0
        or pinned != total
        or pinned < min_pinned
    ):
        raise SystemExit(
            f"CI step failed: {label} (valid={payload.get('lockfile_valid')}, "
            f"total={total}, pinned={pinned}, min_pinned={min_pinned}, unverified={unverified})"
        )
    print(
        f"    lockfile_valid=True, total={total}, pinned={pinned}, "
        f"fetch_enabled={enabled}, unverified_upstream={unverified}"
    )
    print(f"<<< [{label}] OK ({dt:.2f}s)")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    py = sys.executable
    t_all = time.monotonic()

    style_extra_args = ["--fail-on-soft"] if args.fail_on_soft_style else []
    style_label_suffix = " [Fail-on-Soft]" if args.fail_on_soft_style else ""

    # 1. Structural & Editorial Hygiene Gates
    run_step("Chapter Anchors", [py, "scripts/chapter_anchors.py", "--check"])
    run_step("Bilingual Language Bars", [py, "scripts/language_bars.py", "--check"])
    run_step(
        f"Style Lint ZH (Hard Gates + Soft Telemetry){style_label_suffix}",
        [py, "scripts/style_lint.py", "--strict", *style_extra_args, *STYLE_LINT_ZH_TARGETS],
    )
    run_step(
        f"Style Lint EN (Hard Gates + Soft Telemetry){style_label_suffix}",
        [py, "scripts/style_lint.py", "--strict", *style_extra_args, "--en", *STYLE_LINT_EN_TARGETS],
    )

    # 2. Course Home, README SVGs, Browser Labs, Upstream Lockfile & 169-Figure/99-Report Gates
    run_step("Course Home Portable ZH", [py, "scripts/course_home/export_portable.py", "--check"])
    run_step("Course Home Portable EN", [py, "scripts/course_home_en/export_portable.py", "--check"])
    run_step("README SVGs Check", [py, "scripts/generate_readme_svgs.py", "--check"])

    node_bin = shutil.which("node")
    if node_bin:
        run_step("Browser Labs Check", [node_bin, "assets/readme/lab/export-labs.mjs", "--check"])
    elif os.environ.get("CI"):
        raise SystemExit("CI step failed: 'node' executable not found in PATH for Browser Labs Check")
    else:
        print("\n>>> [Browser Labs Check] SKIPPED ('node' executable not found in PATH)")

    run_lockfile_verify(py)
    run_step("Benchmark protocol and table checks", [py, "scripts/benchmark_evidence.py"])
    run_step("Benchmark follow-up readings", [py, "scripts/review_benchmark_cells.py"])
    run_step("Bilingual section and risk review", [py, "scripts/bilingual_triage.py"])
    run_step("Figure evidence and source mapping", [py, "scripts/figure_evidence.py"])
    run_step("Duplex replay records", [py, "scripts/replay_duplex.py", "--check", "reports/replay_duplex.json"])
    run_step("PCM and recorded speech inventory", [py, "scripts/audit_audio_inventory.py"])
    run_step("Source evidence ledger", [py, "scripts/review_evidence.py", "--check"])
    run_step("Evidence line relocation check", [py, "scripts/relocate_evidence_lines.py", "--check"])
    run_step("Exercise references and bilingual trace", [py, "scripts/check_exercise_catalog.py", "--run"])
    run_step("Portable Figure & 99-Report Checks", [py, "scripts/portable_figure_report_checks.py"])
    run_step(
        "Phase 2 Conservation vs 2996be9 (Migration + Approved Deltas)",
        [
            py,
            "scripts/verify_phase2_conservation.py",
            "--verify",
            "--mode",
            "migration",
            "--baseline",
            "reports/phase2_conservation_baseline_2996be9.json",
            "--chapter-mapping",
            "reports/carbon_phase2_chapter_mapping_2026-12-21.json",
            "--allow-approved-deltas",
            "reports/phase2_batch5_approved_deltas.json",
        ],
    )
    run_step(
        "Phase 2 Conservation vs Batch 5 Snapshot (Exact Baseline Lock)",
        [
            py,
            "scripts/verify_phase2_conservation.py",
            "--verify",
            "--mode",
            "baseline",
            "--baseline",
            "reports/phase2_conservation_batch5.json",
        ],
    )

    # 3. Executable Zero-GPU Labs, Experiments & Audio Manifests
    run_step("Quickstart Demo", [py, "-m", "codes.chapters.ch00.quickstart_demo"])
    run_step("Ch 00 Exercises", [py, "-m", "codes.chapters.ch00.chapter00_exercises"])

    chapters_root = ROOT / "codes" / "chapters"
    exp_scripts = sorted(chapters_root.glob("ch*/chapter*_experiments.py"))
    if len(exp_scripts) != EXPECTED_EXPERIMENT_SCRIPTS:
        raise SystemExit(
            f"Expected {EXPECTED_EXPERIMENT_SCRIPTS} chapter experiment scripts, found {len(exp_scripts)}"
        )
    for exp_script in exp_scripts:
        mod = ".".join(exp_script.relative_to(ROOT).with_suffix("").parts)
        run_step(f"Experiments {exp_script.parent.name}", [py, "-m", mod])

    apx_scripts = sorted(chapters_root.glob("appendix_*/verify_*.py"))
    if len(apx_scripts) != EXPECTED_APPENDIX_SCRIPTS:
        raise SystemExit(
            f"Expected {EXPECTED_APPENDIX_SCRIPTS} appendix verifier scripts, found {len(apx_scripts)}"
        )
    for apx_script in apx_scripts:
        mod = ".".join(apx_script.relative_to(ROOT).with_suffix("").parts)
        run_step(f"Appendix {apx_script.parent.name}", [py, "-m", mod])

    aud_scripts = sorted(chapters_root.glob("ch*/examples/generate_ch*_audio.py"))
    if len(aud_scripts) != EXPECTED_AUDIO_GENERATORS:
        raise SystemExit(
            f"Expected {EXPECTED_AUDIO_GENERATORS} audio manifest scripts, found {len(aud_scripts)}"
        )
    for aud_script in aud_scripts:
        mod = ".".join(aud_script.relative_to(ROOT).with_suffix("").parts)
        run_step(f"Audio Manifest {aud_script.parents[1].name}", [py, "-m", mod, "--check"])

    # 4. Unit Test Suite & Full Bilingual Publication Gates
    run_step("Unit Tests", [py, "-m", "unittest", "discover", "-s", "tests", "-v"])
    run_step("Publication Quality Gate (ZH)", [py, "scripts/quality_check.py"])
    run_step("Publication Quality Gate (EN)", [py, "scripts/quality_check_en.py"])

    print(f"\n=== ALL PORTABLE CI GATES PASSED ({time.monotonic() - t_all:.2f}s) ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
