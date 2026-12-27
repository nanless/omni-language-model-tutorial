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
from scripts.manifest_utils import load_manifest, quality_floors, workflow_stage

EXPECTED_EXPERIMENT_SCRIPTS = 19
EXPECTED_APPENDIX_SCRIPTS = 3
EXPECTED_AUDIO_GENERATORS = 18

# C-class tests (31 suites) deferred during Phase A `zh-dev` rewrite and restored in `full-release`.
PHASE_BC_RELEASE_ONLY_TESTS: frozenset[str] = frozenset({
    # C1: legacy Phase 2 conservation & exact equation-count matrix locks
    "test_phase2_conservation.py",
    "test_phase2_batch3_option_c.py",
    "test_phase2_batch2_part0_2.py",
    "test_edition_contracts.py",
    # C2: Phase B bilingual 1:1 parity, EN figure translation & live site/PDF locks
    "test_bilingual_examples.py",
    "test_bilingual_triage.py",
    "test_build_site_and_pdf.py",
    "test_pdf_comparison.py",
    "test_phase1b_regressions.py",  # Phase B EN figure translation table (`figure_en_translations.json`), bilingual 14-fig re-render & `-en.svg` locks
    "test_phase2_batch0_pdf_compact.py",
    "test_phase5_pdf_regressions.py",
    "test_publication_regressions.py",
    "test_quality_gates_adversarial.py",
    "test_revision_publication.py",
    # C3: live line-number fingerprint & frozen snapshot locks
    "test_benchmark_followup.py",  # Frozen historical followup benchmark snapshot (`2026-12-13` SHA-256 & 176-row catalog lock)
    "test_claim_evidence.py",
    "test_evidence_search.py",  # Live `relocate_evidence_lines` line-number fingerprint & 1154/866/176/92 frozen index lock
    "test_paper_readings.py",  # Live line-number bindings for paper_readings.tsv; deferred during Chinese rewrite
    "test_relocate_evidence_lines.py",
    "test_revision_evidence.py",
    "test_revision_figure_evidence.py",
    # C4: mixed bilingual/legacy prose-coupled suites
    "test_phase1a_regressions.py",  # Legacy 1.x Ch17 top-25-line `#sec-5-2` header & bilingual README/site prose lock
    "test_phase2_regressions.py",  # Legacy Ch00 135 KB byte floor, legacy emoji `'🌱'`, bilingual `site_en/` & `relocate_evidence_lines` locks
    "test_phase3_regressions.py",  # Bilingual `site_en/`, legacy patch equation tag `eq-6-27a`, legacy `[合成机理听觉示意]` literal & `relocate_evidence_lines` locks
    "test_phase4_regressions.py",  # Legacy 1.x HB-05 literal H2 heading list & bilingual site parity lock
    "test_revision_a.py",
    "test_revision_contracts.py",  # Legacy 1.x bilingual Ch15 table row & ch05 CLI trace literal wording lock
    "test_revision_handbooks.py",
    "test_revision_c09.py",
    "test_revision_ch16_18.py",
    "test_revision_streaming_metrics.py",
})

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
        "--profile",
        choices=("auto", "zh-dev", "full-release"),
        default="auto",
        help=(
            "CI execution profile: 'zh-dev' skips legacy Phase 2 conservation & Phase B EN 1:1 locks "
            "and runs fact preservation, ZH style lint, and A+B evergreen unit tests; "
            "'full-release' runs the complete bilingual publication CI; "
            "'auto' chooses 'zh-dev' when workflow_stage=='zh_rewrite', else 'full-release'."
        ),
    )
    parser.add_argument(
        "--fail-on-soft-style",
        action="store_true",
        help="Forward --fail-on-soft to style_lint.py to enforce zero soft editorial warnings.",
    )
    parser.add_argument(
        "--strict-chapters",
        action="append",
        default=None,
        help=(
            "Forward --strict-chapters to style_lint.py to enforce G1/G2/G5/G7 hard gates on signed-off chapters "
            "(repeat flag or pass comma-separated list)."
        ),
    )
    parser.add_argument(
        "--baseline-ref",
        default=None,
        help="Forward --baseline-ref to audit_fact_preservation.py for Formula Diff Guard & numeric fact checks.",
    )
    parser.add_argument(
        "--require-figure-layout-audit",
        action="store_true",
        help=(
            "Fail instead of skipping scripts/audit_figure_layout.py when the canonical authoring "
            "font stack (PingFang SC + Helvetica Neue + condensed print-floor sans) is unavailable."
        ),
    )
    return parser


CANONICAL_PRIMARY_CJK_FONT = "PingFang SC"
CANONICAL_PRIMARY_EN_FONT = "Helvetica Neue"
CANONICAL_CONDENSED_PRINT_SANS: tuple[str, ...] = (
    "Arial Narrow",
    "Liberation Sans Narrow",
    "Roboto Condensed",
)


def canonical_figure_layout_font_status() -> tuple[bool, str]:
    """Return (available, detail) for the canonical Matplotlib authoring font stack.

    Headless cross-OS CI runners (ubuntu-latest, windows-latest, or macos-15 VMs without
    on-demand MobileAsset PingFang.ttc) cannot reproduce PingFang SC + Helvetica Neue glyph
    metrics when re-rendering all 338 PNGs live, so portable CI skips only the font-metric
    live re-render step with an explicit diagnostic unless --require-figure-layout-audit is set.
    """
    import matplotlib.font_manager as fm
    from scripts import quant_style as qs

    qs.register_system_cjk_fonts()
    faces = {f.name for f in fm.fontManager.ttflist}
    cjk = qs.resolve_cjk_font()
    missing: list[str] = []

    if cjk != CANONICAL_PRIMARY_CJK_FONT or CANONICAL_PRIMARY_CJK_FONT not in faces:
        missing.append(f"primary CJK '{CANONICAL_PRIMARY_CJK_FONT}' (resolved '{cjk}')")
    if CANONICAL_PRIMARY_EN_FONT not in faces:
        missing.append(f"primary EN '{CANONICAL_PRIMARY_EN_FONT}'")

    condensed_matches = [name for name in CANONICAL_CONDENSED_PRINT_SANS if name in faces]
    if not condensed_matches:
        missing.append(
            "condensed print-floor EN face ("
            + " / ".join(f"'{n}'" for n in CANONICAL_CONDENSED_PRINT_SANS)
            + ")"
        )
    elif not qs._PRINT_SANS or qs._PRINT_SANS[0] not in CANONICAL_CONDENSED_PRINT_SANS:
        active_print = qs._PRINT_SANS[0] if qs._PRINT_SANS else "<none>"
        missing.append(f"quant_style._PRINT_SANS[0] active condensed face (got '{active_print}')")

    if missing:
        return False, "missing " + "; ".join(missing)
    return (
        True,
        f"canonical authoring fonts active (CJK='{cjk}', EN='{CANONICAL_PRIMARY_EN_FONT}', "
        f"condensed='{condensed_matches[0]}')",
    )


def resolve_ci_profile(cli_profile: str, manifest: dict | None = None) -> str:
    if cli_profile in {"zh-dev", "full-release"}:
        return cli_profile
    stage = workflow_stage(manifest)
    return "zh-dev" if stage == "zh_rewrite" else "full-release"


def should_run_legacy_phase2_conservation(manifest: dict | None = None, root: Path = ROOT) -> bool:
    """Run legacy 1.x `verify_phase2_conservation.py` only when legacy markers exist and v2 refactor is inactive."""
    data = manifest if manifest is not None else load_manifest(root)
    if isinstance(data.get("v2_architecture"), dict) and data["v2_architecture"]:
        return False
    return (
        (root / "reports" / "phase2_conservation_baseline_2996be9.json").is_file()
        and (root / "reports" / "phase2_conservation_batch5.json").is_file()
    )


def discover_evergreen_test_modules(root: Path = ROOT) -> list[str]:
    """Return dotted unittest module names for A+B evergreen suites (excluding Phase B/C locks)."""
    tests_dir = root / "tests"
    modules: list[str] = []
    for path in sorted(tests_dir.glob("test_*.py")):
        if path.name in PHASE_BC_RELEASE_ONLY_TESTS:
            continue
        modules.append(f"tests.{path.stem}")
    return modules


def collect_prose_lint_en_targets(root: Path = ROOT) -> list[str]:
    """Expand EN Markdown files in Python (Windows-safe, no shell globbing required)."""
    targets: list[str] = []
    for rel_dir in ("chapters_en", "codes/chapters/ch00/research_en", "exercises_en"):
        base_dir = root / rel_dir
        if not base_dir.is_dir():
            continue
        for md_path in sorted(base_dir.glob("*.md")):
            if md_path.name.startswith("._"):
                continue
            targets.append(md_path.relative_to(root).as_posix())
    readme_en = root / "README_EN.md"
    if readme_en.is_file():
        targets.append("README_EN.md")
    return targets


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

    manifest = load_manifest()
    active_profile = resolve_ci_profile(args.profile, manifest)
    print(f"=== PORTABLE CI PROFILE: {active_profile} (workflow_stage={workflow_stage(manifest)}) ===")

    style_extra_args = ["--fail-on-soft"] if args.fail_on_soft_style else []
    if args.strict_chapters:
        for item in args.strict_chapters:
            style_extra_args.extend(["--strict-chapters", item])
    style_label_suffix = " [Fail-on-Soft]" if args.fail_on_soft_style else ""

    fact_audit_cmd = [py, "scripts/audit_fact_preservation.py", "--mode", "check"]
    if args.baseline_ref:
        fact_audit_cmd.extend(["--baseline-ref", args.baseline_ref])

    if active_profile == "zh-dev":
        # Phase A Chinese-first dev profile:
        # Skips legacy verify_phase2_conservation.py and Phase B bilingual 1:1 locks (preserving all files).
        run_step("Fact Preservation & Cutoff Date Audit", fact_audit_cmd)
        run_step(
            f"Style Lint ZH (Hard Gates + G1/G2/G5/G7 Telemetry){style_label_suffix}",
            [py, "scripts/style_lint.py", "--strict", *style_extra_args, *STYLE_LINT_ZH_TARGETS],
        )
        run_lockfile_verify(py)

        evergreen_modules = discover_evergreen_test_modules(ROOT)
        if not evergreen_modules:
            raise SystemExit("CI step failed: no A+B evergreen unit test modules discovered")
        run_step(
            f"Evergreen Unit Tests (A+B: {len(evergreen_modules)} suites)",
            [py, "-m", "unittest", "-v", *evergreen_modules],
        )
        print(f"\n=== ALL PORTABLE CI GATES PASSED [zh-dev] ({time.monotonic() - t_all:.2f}s) ===")
        return 0

    # Full-release bilingual CI profile
    # 1. Structural, Fact-Preservation & Editorial Hygiene Gates
    run_step("Fact Preservation & Cutoff Date Audit", fact_audit_cmd)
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
    run_step("Teaching SVGs Check", [py, "scripts/svg_kit/build_all.py", "--check"])
    run_step("English Chapter SVGs Check", [py, "scripts/make_svgs_en.py", "--check"])
    run_step("Audio Waveform Peaks Check", [py, "scripts/build_audio_peaks.py", "--check"])
    run_step("Site Data Bundle Check", [py, "scripts/site_data_bundle.py", "--check"])
    run_step("Real-Voice Fade & SHA Check", [py, "scripts/apply_real_voice_fade.py", "--check"])
    run_step("Bilingual Glossary Sync Check", [py, "scripts/sync_glossary.py", "--check"])
    run_step("v2.0 SSOT Artifacts Sync Check", [py, "scripts/sync_ssot_artifacts.py", "--check"])
    run_step("v2.0 Audio Pack v2 Acoustic & Provenance Audit", [py, "scripts/audit_audio_v2.py"])
    prose_en_files = collect_prose_lint_en_targets(ROOT)
    if not prose_en_files:
        raise SystemExit("CI step failed: no English Markdown targets discovered for prose_lint_en.py")
    run_step(
        f"v2.0 Native-English Prose Lint ({len(prose_en_files)} files)",
        [py, "scripts/prose_lint_en.py", "--strict", "--files", *prose_en_files],
    )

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
    fonts_ok, fonts_detail = canonical_figure_layout_font_status()
    if fonts_ok:
        print(f"\n    [Figure Layout Audit Fonts] {fonts_detail}")
        run_step(
            "Bilingual Figure Layout & Typography Audit",
            [py, "scripts/audit_figure_layout.py", "--lang", "both", "--fail-on-error"],
        )
    elif args.require_figure_layout_audit:
        raise SystemExit(
            "CI step failed: Bilingual Figure Layout & Typography Audit required but "
            f"canonical authoring font stack unavailable ({fonts_detail})"
        )
    else:
        print(
            "\n>>> [Bilingual Figure Layout & Typography Audit] SKIPPED "
            f"(non-canonical CI runner font stack: {fonts_detail}; "
            "run on canonical authoring host or pass --require-figure-layout-audit to enforce)"
        )
    if should_run_legacy_phase2_conservation(manifest, ROOT):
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
    else:
        print(
            "\n>>> [Phase 2 Conservation (Legacy 1.x 2996be9/Batch5)] SKIPPED "
            "(v2_architecture active in scripts/book_manifest.json)"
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
