#!/usr/bin/env python3
"""Cross-platform portable CI entrypoint for omni-language-model-tutorial."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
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
from scripts.manifest_utils import (
    is_v3_active,
    is_v4_active,
    load_manifest,
    pdf_delivery_mode,
    quality_floors,
    workflow_stage,
)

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
    "exercises",
    "codes/chapters/ch00/research",
    "codes/chapters/ch00/COVERAGE.md",
    "codes/chapters/ch00/THIRD_PARTY.md",
    "README.md",
    "scripts/README.md",
    "codes/chapters/README.md",
    "codes/chapters/ch00/upstream/README.md",
    "codes/kernels/README.md",
    "codes/recipes/README.md",
    "ecosystem/README.md",
    "docs/extensions/README.md",
]
STYLE_LINT_EN_TARGETS = [
    "chapters_en",
    "exercises_en",
    "codes/chapters/ch00/research_en",
    "codes/chapters/ch00/COVERAGE_EN.md",
    "codes/chapters/ch00/THIRD_PARTY_EN.md",
    "README_EN.md",
    "scripts/README_EN.md",
    "codes/chapters/README_EN.md",
    "codes/chapters/ch00/upstream/README_EN.md",
    "codes/kernels/README_EN.md",
    "codes/recipes/README_EN.md",
    "ecosystem/README_EN.md",
    "docs/extensions/README_EN.md",
]
STYLE_LINT_DYNAMIC_MIXED_DIRS: tuple[str, ...] = (
    "ecosystem",
    "docs/extensions",
)


@dataclass(frozen=True)
class CIStep:
    label: str
    cmd: tuple[str, ...] = ()
    kind: str = "command"  # "command" | "lockfile" | "skip"
    skip_reason: str = ""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Cross-platform portable CI entrypoint for omni-language-model-tutorial."
    )
    parser.add_argument(
        "--profile",
        choices=("auto", "zh-dev", "ci-headless", "full-release"),
        default="auto",
        help=(
            "CI execution profile: 'zh-dev' runs all 8 fact guards (N-01..N-08), ZH style lint, core SSOT/code/audio "
            "checks, and A+B evergreen unit tests while skipping untranslated EN & heavy local PDF locks; "
            "'ci-headless' runs all 8 guards (N-01..N-08), full bilingual/media/SSOT/evidence gates, offline unit tests, "
            "and quality_check{,_en}.py --pdf-mode release-manifest (for headless GitHub Actions CI); "
            "'full-release' runs the complete local publication CI with manifest-driven PDF verification; "
            "'auto' chooses 'zh-dev' when workflow_stage=='zh_rewrite', else 'full-release'."
        ),
    )
    parser.add_argument(
        "--pdf-mode",
        choices=("auto", "local", "release-manifest"),
        default=None,
        help=(
            "Optional --pdf-mode forwarded to quality_check.py / quality_check_en.py "
            "(defaults to 'release-manifest' in 'ci-headless', or manifest pdf_delivery_mode in 'full-release')."
        ),
    )
    parser.add_argument(
        "--list-steps",
        action="store_true",
        help="Print the ordered execution plan for the resolved profile without running any step.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Alias for --list-steps: display the resolved profile step plan and exit 0.",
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
    if cli_profile in {"zh-dev", "ci-headless", "full-release"}:
        return cli_profile
    stage = workflow_stage(manifest)
    return "zh-dev" if stage == "zh_rewrite" else "full-release"


def legacy_phase2_conservation_skip_reason(
    manifest: dict | None = None,
    root: Path = ROOT,
) -> str | None:
    """Return skip reason when legacy 1.x `verify_phase2_conservation.py` should be skipped, else None."""
    data = manifest if manifest is not None else load_manifest(root)
    if is_v4_active(data):
        return (
            "v4_architecture / zh_rewrite"
            if data.get("workflow_stage") == "zh_rewrite"
            else "v4_architecture active in scripts/book_manifest.json"
        )
    if is_v3_active(data) or data.get("workflow_stage") == "zh_rewrite":
        return "v3_architecture / zh_rewrite"
    if isinstance(data.get("v2_architecture"), dict) and data["v2_architecture"]:
        return "v2_architecture active in scripts/book_manifest.json"
    if not (
        (root / "reports" / "phase2_conservation_baseline_2996be9.json").is_file()
        and (root / "reports" / "phase2_conservation_batch5.json").is_file()
    ):
        return "legacy 1.x baseline snapshots absent"
    return None


def should_run_legacy_phase2_conservation(manifest: dict | None = None, root: Path = ROOT) -> bool:
    """Run legacy 1.x `verify_phase2_conservation.py` only when legacy markers exist and v2/v3 refactor is inactive."""
    return legacy_phase2_conservation_skip_reason(manifest, root) is None


def discover_evergreen_test_modules(root: Path = ROOT) -> list[str]:
    """Return dotted unittest module names for A+B evergreen suites (excluding Phase B/C locks)."""
    tests_dir = root / "tests"
    modules: list[str] = []
    for path in sorted(tests_dir.glob("test_*.py")):
        if path.name in PHASE_BC_RELEASE_ONLY_TESTS:
            continue
        modules.append(f"tests.{path.stem}")
    v3_guards = tests_dir / "test_v3_fact_guards.py"
    if v3_guards.is_file() and "tests.test_v3_fact_guards" not in modules:
        modules.append("tests.test_v3_fact_guards")
    return modules


def collect_style_lint_targets(*, english: bool = False, root: Path = ROOT) -> list[str]:
    """Collect style_lint targets including dynamic `ecosystem/*.md` and `docs/extensions/*.md` pages."""
    base_targets = STYLE_LINT_EN_TARGETS if english else STYLE_LINT_ZH_TARGETS
    targets: list[str] = []
    seen: set[str] = set()

    def _add(rel_path: str) -> None:
        if rel_path not in seen:
            seen.add(rel_path)
            targets.append(rel_path)

    for rel in base_targets:
        if (root / rel).exists():
            _add(rel)

    if english:
        for opt_en in ("codes/kernels/README_EN.md", "codes/recipes/README_EN.md"):
            if (root / opt_en).is_file():
                _add(opt_en)

    for rel_dir in STYLE_LINT_DYNAMIC_MIXED_DIRS:
        base_dir = root / rel_dir
        if not base_dir.is_dir():
            continue
        pattern = "*_EN.md" if english else "*.md"
        for md_path in sorted(base_dir.glob(pattern)):
            if md_path.name.startswith("._"):
                continue
            if not english and md_path.name.endswith("_EN.md"):
                continue
            _add(md_path.relative_to(root).as_posix())

    return targets


def collect_prose_lint_en_targets(root: Path = ROOT) -> list[str]:
    """Expand EN Markdown files in Python (Windows-safe, no shell globbing required)."""
    targets: list[str] = []
    seen: set[str] = set()

    def _add(rel_path: str) -> None:
        if rel_path not in seen:
            seen.add(rel_path)
            targets.append(rel_path)

    for rel_dir in ("chapters_en", "codes/chapters/ch00/research_en", "exercises_en"):
        base_dir = root / rel_dir
        if not base_dir.is_dir():
            continue
        for md_path in sorted(base_dir.glob("*.md")):
            if md_path.name.startswith("._"):
                continue
            _add(md_path.relative_to(root).as_posix())
    for rel_dir in STYLE_LINT_DYNAMIC_MIXED_DIRS:
        base_dir = root / rel_dir
        if not base_dir.is_dir():
            continue
        for md_path in sorted(base_dir.glob("*_EN.md")):
            if md_path.name.startswith("._"):
                continue
            _add(md_path.relative_to(root).as_posix())
    readme_en = root / "README_EN.md"
    if readme_en.is_file():
        _add("README_EN.md")
    return targets


def build_six_fact_guard_steps(py: str) -> list[CIStep]:
    """Return the 8 Wave-0/v4.0 fact & integrity guards (N-01..N-08)."""
    return [
        CIStep(
            label="Guard N-01: arXiv ID Allowlist & Denylist",
            cmd=(py, "scripts/verify_arxiv_ids.py", "--check"),
        ),
        CIStep(
            label="Guard N-02: Global Counts & Registry SSOT",
            cmd=(py, "scripts/sync_counts_ssot.py", "--check"),
        ),
        CIStep(
            label="Guard N-03: Arithmetic & Count-Closure Audit",
            cmd=(py, "scripts/audit_arithmetic_consistency.py", "--strict"),
        ),
        CIStep(
            label="Guard N-04: Paper Figures Compliance Audit",
            cmd=(py, "scripts/audit_paper_figures.py", "--strict", "--allow-staged-pool"),
        ),
        CIStep(
            label="Guard N-05: Real-Bench Opus Audio Audit",
            cmd=(py, "scripts/audit_audio_real_bench.py"),
        ),
        CIStep(
            label="Guard N-06: PDF Manifest & Integrity Check",
            cmd=(py, "scripts/download_pdfs.py", "--check-manifest"),
        ),
        CIStep(
            label="Guard N-07: Audio Anti-Fabrication Provenance",
            cmd=(py, "scripts/audit_audio_provenance.py", "--strict"),
        ),
        CIStep(
            label="Guard N-08: Zero-PUBD Glossary DAG",
            cmd=(py, "scripts/audit_zero_pubd.py", "--check-dag"),
        ),
    ]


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


def build_ci_plan(
    *,
    active_profile: str,
    manifest: dict,
    py: str,
    style_extra_args: list[str],
    style_label_suffix: str,
    baseline_ref: str | None = None,
    require_figure_layout_audit: bool = False,
    pdf_mode: str | None = None,
    root: Path = ROOT,
) -> list[CIStep]:
    """Build the ordered execution plan for `zh-dev`, `ci-headless`, or `full-release`."""
    steps: list[CIStep] = []

    fact_audit_cmd = [py, "scripts/audit_fact_preservation.py", "--mode", "check"]
    if baseline_ref:
        fact_audit_cmd.extend(["--baseline-ref", baseline_ref])

    zh_style_targets = collect_style_lint_targets(english=False, root=root)
    en_style_targets = collect_style_lint_targets(english=True, root=root)

    if active_profile == "zh-dev":
        # Wave 1-9a Chinese-first development profile:
        # Runs all 8 fact guards (N-01..N-08), ZH style lint, core SSOT/code/audio checks, and evergreen tests.
        steps.append(CIStep("Fact Preservation & Cutoff Date Audit", tuple(fact_audit_cmd)))
        steps.extend(build_six_fact_guard_steps(py))
        steps.append(
            CIStep(
                f"Style Lint ZH (Hard Gates + G1/G2/G5/G7 Telemetry){style_label_suffix}",
                (py, "scripts/style_lint.py", "--strict", *style_extra_args, *zh_style_targets),
            )
        )
        steps.append(CIStep("Chapter Anchors", (py, "scripts/chapter_anchors.py", "--check")))
        steps.append(CIStep("Bilingual Language Bars", (py, "scripts/language_bars.py", "--check")))
        steps.append(CIStep("Bilingual Glossary Sync Check", (py, "scripts/sync_glossary.py", "--check")))
        steps.append(CIStep("SSOT Artifacts Sync Check", (py, "scripts/sync_ssot_artifacts.py", "--check")))
        steps.append(
            CIStep(
                "Upstream Lockfile Verify",
                (py, "codes/chapters/ch00/upstream/fetch_upstreams.py", "--verify", "--report"),
                kind="lockfile",
            )
        )
        steps.append(CIStep("Omni-Lab Doctor Audio Check", (py, "scripts/omni_lab.py", "doctor", "--audio")))
        steps.append(CIStep("Workshops Smoke Check (5 workshops / 28 tests)", (py, "scripts/omni_lab.py", "workshop", "smoke")))
        steps.append(
            CIStep(
                "review_evidence.py",
                kind="skip",
                skip_reason="zh-dev: deferred until bilingual sync",
            )
        )
        steps.append(
            CIStep(
                "verify_phase2_conservation.py",
                kind="skip",
                skip_reason=legacy_phase2_conservation_skip_reason(manifest, root) or "v3_architecture / zh_rewrite",
            )
        )
        steps.append(
            CIStep(
                "prose_lint_en.py",
                kind="skip",
                skip_reason="zh-dev skips untranslated EN prose lint",
            )
        )
        steps.append(
            CIStep(
                "quality_check.py / quality_check_en.py",
                kind="skip",
                skip_reason="zh-dev skips EN parity & heavy local PDF verification",
            )
        )
        evergreen_modules = discover_evergreen_test_modules(root)
        if not evergreen_modules:
            raise SystemExit("CI step failed: no A+B evergreen unit test modules discovered")
        steps.append(
            CIStep(
                f"Evergreen Unit Tests (A+B: {len(evergreen_modules)} suites)",
                (py, "-m", "unittest", "-v", *evergreen_modules),
            )
        )
        return steps

    # Full bilingual pipeline (`ci-headless` and `full-release`)
    # 1. Fact-Preservation, 8 Fact Guards (N-01..N-08), Structural & Editorial Hygiene Gates
    steps.append(CIStep("Fact Preservation & Cutoff Date Audit", tuple(fact_audit_cmd)))
    steps.extend(build_six_fact_guard_steps(py))
    steps.append(CIStep("Chapter Anchors", (py, "scripts/chapter_anchors.py", "--check")))
    steps.append(CIStep("Bilingual Language Bars", (py, "scripts/language_bars.py", "--check")))
    steps.append(
        CIStep(
            f"Style Lint ZH (Hard Gates + Soft Telemetry){style_label_suffix}",
            (py, "scripts/style_lint.py", "--strict", *style_extra_args, *zh_style_targets),
        )
    )
    steps.append(
        CIStep(
            f"Style Lint EN (Hard Gates + Soft Telemetry){style_label_suffix}",
            (py, "scripts/style_lint.py", "--strict", *style_extra_args, "--en", *en_style_targets),
        )
    )

    # 2. Course Home, SVGs, Audio/Peaks, SSOT, Prose Lint EN, Browser Labs, Lockfile & Evidence Gates
    steps.append(CIStep("Course Home Portable ZH", (py, "scripts/course_home/export_portable.py", "--check")))
    steps.append(CIStep("Course Home Portable EN", (py, "scripts/course_home_en/export_portable.py", "--check")))
    steps.append(CIStep("README SVGs Check", (py, "scripts/generate_readme_svgs.py", "--check")))
    steps.append(CIStep("Teaching SVGs Check", (py, "scripts/svg_kit/build_all.py", "--check")))
    steps.append(CIStep("English Chapter SVGs Check", (py, "scripts/make_svgs_en.py", "--check")))
    steps.append(CIStep("Audio Waveform Peaks Check", (py, "scripts/build_audio_peaks.py", "--check")))
    steps.append(CIStep("Site Data Bundle Check", (py, "scripts/site_data_bundle.py", "--check")))
    steps.append(CIStep("Real-Voice Fade & SHA Check", (py, "scripts/apply_real_voice_fade.py", "--check")))
    steps.append(CIStep("Bilingual Glossary Sync Check", (py, "scripts/sync_glossary.py", "--check")))
    steps.append(CIStep("SSOT Artifacts Sync Check", (py, "scripts/sync_ssot_artifacts.py", "--check")))
    steps.append(CIStep("Audio Pack v2 Acoustic & Provenance Audit", (py, "scripts/audit_audio_v2.py")))
    steps.append(CIStep("Omni-Lab Doctor Audio Check", (py, "scripts/omni_lab.py", "doctor", "--audio")))
    steps.append(CIStep("Workshops Smoke Check (5 workshops / 28 tests)", (py, "scripts/omni_lab.py", "workshop", "smoke")))

    prose_en_files = collect_prose_lint_en_targets(root)
    if not prose_en_files:
        raise SystemExit("CI step failed: no English Markdown targets discovered for prose_lint_en.py")
    steps.append(
        CIStep(
            f"Native-English Prose Lint ({len(prose_en_files)} files)",
            (py, "scripts/prose_lint_en.py", "--strict", "--files", *prose_en_files),
        )
    )

    node_bin = shutil.which("node")
    if node_bin:
        steps.append(CIStep("Browser Labs Check", (node_bin, "assets/readme/lab/export-labs.mjs", "--check")))
    elif os.environ.get("CI"):
        raise SystemExit("CI step failed: 'node' executable not found in PATH for Browser Labs Check")
    else:
        steps.append(
            CIStep(
                "Browser Labs Check",
                kind="skip",
                skip_reason="'node' executable not found in PATH",
            )
        )

    steps.append(
        CIStep(
            "Upstream Lockfile Verify",
            (py, "codes/chapters/ch00/upstream/fetch_upstreams.py", "--verify", "--report"),
            kind="lockfile",
        )
    )
    steps.append(CIStep("Benchmark protocol and table checks", (py, "scripts/benchmark_evidence.py")))
    steps.append(CIStep("Benchmark follow-up readings", (py, "scripts/review_benchmark_cells.py")))
    steps.append(CIStep("Bilingual section and risk review", (py, "scripts/bilingual_triage.py")))
    steps.append(CIStep("Figure evidence and source mapping", (py, "scripts/figure_evidence.py")))
    steps.append(CIStep("Duplex replay records", (py, "scripts/replay_duplex.py", "--check", "reports/replay_duplex.json")))
    steps.append(CIStep("PCM and recorded speech inventory", (py, "scripts/audit_audio_inventory.py")))
    steps.append(CIStep("Source evidence ledger", (py, "scripts/review_evidence.py", "--check")))
    steps.append(CIStep("Evidence line relocation check", (py, "scripts/relocate_evidence_lines.py", "--check")))
    steps.append(CIStep("Exercise references and bilingual trace", (py, "scripts/check_exercise_catalog.py", "--run")))
    steps.append(CIStep("Portable Figure & 99-Report Checks", (py, "scripts/portable_figure_report_checks.py")))

    fonts_ok, fonts_detail = canonical_figure_layout_font_status()
    if fonts_ok:
        steps.append(
            CIStep(
                f"Bilingual Figure Layout & Typography Audit ({fonts_detail})",
                (py, "scripts/audit_figure_layout.py", "--lang", "both", "--fail-on-error"),
            )
        )
    elif require_figure_layout_audit:
        raise SystemExit(
            "CI step failed: Bilingual Figure Layout & Typography Audit required but "
            f"canonical authoring font stack unavailable ({fonts_detail})"
        )
    else:
        steps.append(
            CIStep(
                "Bilingual Figure Layout & Typography Audit",
                kind="skip",
                skip_reason=(
                    f"non-canonical CI runner font stack: {fonts_detail}; "
                    "run on canonical authoring host or pass --require-figure-layout-audit to enforce"
                ),
            )
        )

    phase2_skip = legacy_phase2_conservation_skip_reason(manifest, root)
    if phase2_skip is None:
        steps.append(
            CIStep(
                "Phase 2 Conservation vs 2996be9 (Migration + Approved Deltas)",
                (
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
                ),
            )
        )
        steps.append(
            CIStep(
                "Phase 2 Conservation vs Batch 5 Snapshot (Exact Baseline Lock)",
                (
                    py,
                    "scripts/verify_phase2_conservation.py",
                    "--verify",
                    "--mode",
                    "baseline",
                    "--baseline",
                    "reports/phase2_conservation_batch5.json",
                ),
            )
        )
    else:
        steps.append(
            CIStep(
                "verify_phase2_conservation.py",
                kind="skip",
                skip_reason=phase2_skip,
            )
        )

    # 3. Executable Zero-GPU Labs, Experiments & Audio Manifests
    steps.append(CIStep("Quickstart Demo", (py, "-m", "codes.chapters.ch00.quickstart_demo")))
    steps.append(CIStep("Ch 00 Exercises", (py, "-m", "codes.chapters.ch00.chapter00_exercises")))

    chapters_root = root / "codes" / "chapters"
    exp_scripts = sorted(chapters_root.glob("ch*/chapter*_experiments.py"))
    if len(exp_scripts) != EXPECTED_EXPERIMENT_SCRIPTS:
        raise SystemExit(
            f"Expected {EXPECTED_EXPERIMENT_SCRIPTS} chapter experiment scripts, found {len(exp_scripts)}"
        )
    for exp_script in exp_scripts:
        mod = ".".join(exp_script.relative_to(root).with_suffix("").parts)
        steps.append(CIStep(f"Experiments {exp_script.parent.name}", (py, "-m", mod)))

    apx_scripts = sorted(chapters_root.glob("appendix_*/verify_*.py"))
    if len(apx_scripts) != EXPECTED_APPENDIX_SCRIPTS:
        raise SystemExit(
            f"Expected {EXPECTED_APPENDIX_SCRIPTS} appendix verifier scripts, found {len(apx_scripts)}"
        )
    for apx_script in apx_scripts:
        mod = ".".join(apx_script.relative_to(root).with_suffix("").parts)
        steps.append(CIStep(f"Appendix {apx_script.parent.name}", (py, "-m", mod)))

    aud_scripts = sorted(chapters_root.glob("ch*/examples/generate_ch*_audio.py"))
    if len(aud_scripts) != EXPECTED_AUDIO_GENERATORS:
        raise SystemExit(
            f"Expected {EXPECTED_AUDIO_GENERATORS} audio manifest scripts, found {len(aud_scripts)}"
        )
    for aud_script in aud_scripts:
        mod = ".".join(aud_script.relative_to(root).with_suffix("").parts)
        steps.append(CIStep(f"Audio Manifest {aud_script.parents[1].name}", (py, "-m", mod, "--check")))

    # 4. Unit Test Suite & Full Bilingual Publication Gates
    steps.append(CIStep("Unit Tests", (py, "-m", "unittest", "discover", "-s", "tests", "-v")))

    effective_pdf_mode = pdf_mode
    if active_profile == "ci-headless" and effective_pdf_mode is None:
        effective_pdf_mode = "release-manifest"

    qc_zh_cmd = [py, "scripts/quality_check.py"]
    qc_en_cmd = [py, "scripts/quality_check_en.py"]
    if effective_pdf_mode is not None:
        qc_zh_cmd.extend(["--pdf-mode", effective_pdf_mode])
        qc_en_cmd.extend(["--pdf-mode", effective_pdf_mode])

    qc_suffix = f" [pdf-mode={effective_pdf_mode}]" if effective_pdf_mode is not None else ""
    steps.append(CIStep(f"Publication Quality Gate (ZH){qc_suffix}", tuple(qc_zh_cmd)))
    steps.append(CIStep(f"Publication Quality Gate (EN){qc_suffix}", tuple(qc_en_cmd)))

    return steps


def _arch_banner_tag(manifest: dict) -> str:
    if is_v4_active(manifest):
        return "v4"
    if is_v3_active(manifest):
        return "v3"
    return "v2"


def print_plan(active_profile: str, manifest: dict, steps: list[CIStep]) -> None:
    print(
        f"=== PORTABLE CI PLAN: {active_profile} "
        f"(workflow_stage={workflow_stage(manifest)}, "
        f"pdf_delivery_mode={pdf_delivery_mode(manifest)}, "
        f"arch={_arch_banner_tag(manifest)}, "
        f"v4_active={is_v4_active(manifest)}, "
        f"v3_active={is_v3_active(manifest)}) ==="
    )
    runnable = 0
    skipped = 0
    for step in steps:
        if step.kind == "skip":
            skipped += 1
            print(f"[SKIP] {step.label} ({step.skip_reason})")
        else:
            runnable += 1
            print(f"[{runnable:02d}] {step.label}")
            print(f"     {' '.join(step.cmd)}")
    print(f"=== PLAN SUMMARY [{active_profile}]: runnable={runnable}, skipped={skipped} ===")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    py = sys.executable
    t_all = time.monotonic()

    manifest = load_manifest()
    active_profile = resolve_ci_profile(args.profile, manifest)

    style_extra_args = ["--fail-on-soft"] if args.fail_on_soft_style else []
    if args.strict_chapters:
        for item in args.strict_chapters:
            style_extra_args.extend(["--strict-chapters", item])
    style_label_suffix = " [Fail-on-Soft]" if args.fail_on_soft_style else ""

    steps = build_ci_plan(
        active_profile=active_profile,
        manifest=manifest,
        py=py,
        style_extra_args=style_extra_args,
        style_label_suffix=style_label_suffix,
        baseline_ref=args.baseline_ref,
        require_figure_layout_audit=args.require_figure_layout_audit,
        pdf_mode=args.pdf_mode,
        root=ROOT,
    )

    if args.list_steps or args.dry_run:
        print_plan(active_profile, manifest, steps)
        return 0

    print(
        f"=== PORTABLE CI PROFILE: {active_profile} "
        f"(workflow_stage={workflow_stage(manifest)}, "
        f"pdf_delivery_mode={pdf_delivery_mode(manifest)}, "
        f"arch={_arch_banner_tag(manifest)}, "
        f"v4_active={is_v4_active(manifest)}, "
        f"v3_active={is_v3_active(manifest)}) ==="
    )
    for step in steps:
        if step.kind == "skip":
            print(f"\n[SKIP] {step.label} ({step.skip_reason})")
        elif step.kind == "lockfile":
            run_lockfile_verify(py)
        else:
            run_step(step.label, list(step.cmd))

    print(f"\n=== ALL PORTABLE CI GATES PASSED [{active_profile}] ({time.monotonic() - t_all:.2f}s) ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
