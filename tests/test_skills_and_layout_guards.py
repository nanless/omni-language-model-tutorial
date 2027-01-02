"""Guardrail tests for workspace skills, figure layout auditing, Pages staging, and glossary integrity."""
from __future__ import annotations

import ast
import itertools
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

import matplotlib
matplotlib.use("Agg")
from matplotlib.patches import Circle, Ellipse, FancyBboxPatch
import matplotlib.pyplot as plt
from matplotlib.transforms import Bbox

from scripts import audit_figure_layout as afl
from scripts import stage_pages
from scripts.build_site import render_markdown

ROOT = Path(__file__).resolve().parents[1]

EXPECTED_SKILLS: frozenset[str] = frozenset({
    "omni-audio-lab-authoring",
    "omni-chapter-evidence-sync",
    "omni-exercises-and-kernels",
    "omni-figure-pipeline",
    "omni-release-and-ci",
    "omni-upstream-and-benchmarks",
})

SKILL_PATH_PREFIXES: tuple[str, ...] = (
    "scripts/",
    "tests/",
    "codes/",
    "docs/",
    "reports/",
    "assets/",
    ".agents/",
    ".github/",
)

# Local-only checkout target explicitly listed in .gitignore (never committed to Git).
RUNTIME_GITIGNORED_PATHS: frozenset[str] = frozenset({
    "codes/chapters/ch00/upstream/_downloads",
})

_SKILL_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_./-])((?:"
    + "|".join(re.escape(p) for p in SKILL_PATH_PREFIXES)
    + r")(?:[A-Za-z0-9_./*<>:@#?$%-]|\{[A-Za-z0-9_.,-]*\})+)"
)
_SIMPLE_BRACE_RE = re.compile(r"\{([^{}]*)\}")


def _expand_simple_brace_path(tok: str) -> list[str]:
    """Expand simple comma-separated brace expressions like ``lab_core.{css,js}``.

    Returns an empty list when braces are unbalanced, nested, contain range
    expressions (``..``), or lack comma-separated alternatives.
    """
    if "{" not in tok and "}" not in tok:
        return [tok]
    parts: list[list[str]] = []
    pos = 0
    for m in _SIMPLE_BRACE_RE.finditer(tok):
        prefix = tok[pos : m.start()]
        if "{" in prefix or "}" in prefix:
            return []
        body = m.group(1)
        if "," not in body or ".." in body:
            return []
        parts.append([prefix])
        parts.append(body.split(","))
        pos = m.end()
    tail = tok[pos:]
    if "{" in tail or "}" in tail:
        return []
    parts.append([tail])
    return ["".join(combo) for combo in itertools.product(*parts)]


def _parse_yaml_frontmatter(text: str) -> dict[str, str]:
    """Parse minimal YAML frontmatter (single-line and folded/literal block scalars)."""
    lines = text.splitlines()
    if len(lines) < 3 or lines[0].strip() != "---":
        raise ValueError("Missing opening '---' frontmatter fence")
    end_idx = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break
    if end_idx is None:
        raise ValueError("Missing closing '---' frontmatter fence")

    data: dict[str, str] = {}
    i = 1
    while i < end_idx:
        line = lines[i]
        if not line.strip() or line.lstrip().startswith("#"):
            i += 1
            continue
        if line[0].isspace() or ":" not in line:
            raise ValueError(f"Malformed frontmatter line {i + 1}: {line!r}")
        key, raw_val = line.split(":", 1)
        key = key.strip()
        val = raw_val.strip()
        if not key:
            raise ValueError(f"Empty key at frontmatter line {i + 1}")
        if val in (">", ">-", "|", "|-"):
            block: list[str] = []
            i += 1
            while i < end_idx and (lines[i].startswith((" ", "\t")) or not lines[i].strip()):
                block.append(lines[i].strip())
                i += 1
            joiner = " " if val.startswith(">") else "\n"
            data[key] = joiner.join(part for part in block if part).strip()
            continue
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        data[key] = val
        i += 1
    return data


def _extract_stage_patterns() -> list[str]:
    """Extract the publication glob `patterns` tuple from `scripts/stage_pages.py` via AST."""
    source = (ROOT / "scripts/stage_pages.py").read_text(encoding="utf-8")
    tree = ast.parse(source, filename="scripts/stage_pages.py")
    stage_fn = next(
        (node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "stage"),
        None,
    )
    if stage_fn is None:
        raise AssertionError("Could not find stage() in scripts/stage_pages.py")
    patterns_node = None
    for node in ast.walk(stage_fn):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "patterns":
                    patterns_node = node.value
                    break
    if not isinstance(patterns_node, (ast.Tuple, ast.List)):
        raise AssertionError("Could not find patterns tuple assignment in stage()")

    out: list[str] = []
    for elt in patterns_node.elts:
        if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
            out.append(elt.value)
        elif isinstance(elt, ast.Starred) and isinstance(elt.value, ast.GeneratorExp):
            # Support `*(f"docs/{stem}.md" for stem in GUIDES)` cleanly without eval().
            out.extend(f"docs/{stem}.md" for stem in stage_pages.GUIDES)
        else:
            raise AssertionError(f"Unsupported pattern AST element: {ast.dump(elt)}")
    return out


class TestSkillsAndLayoutGuards(unittest.TestCase):
    def test_all_workspace_skills_frontmatter_valid(self) -> None:
        skills_dir = ROOT / ".agents/skills"
        skill_files = sorted(skills_dir.glob("*/SKILL.md"))
        found_names = {p.parent.name for p in skill_files}
        self.assertEqual(found_names, EXPECTED_SKILLS)

        for md_path in skill_files:
            with self.subTest(skill=md_path.parent.name):
                fm = _parse_yaml_frontmatter(md_path.read_text(encoding="utf-8"))
                self.assertEqual(fm.get("name"), md_path.parent.name)
                desc = fm.get("description", "").strip()
                self.assertTrue(desc, "Empty skill description")
                self.assertLessEqual(
                    len(desc),
                    1024,
                    f"Skill description exceeds 1024 chars ({len(desc)})",
                )
                self.assertNotIn("<", desc, "Skill description must not contain '<'")
                self.assertNotIn(">", desc, "Skill description must not contain '>'")

    def test_all_workspace_skills_referenced_paths_exist(self) -> None:
        gitignore_text = (ROOT / ".gitignore").read_text(encoding="utf-8")
        missing: list[str] = []
        checked = 0
        brace_expanded_checked = 0
        for md_path in sorted((ROOT / ".agents/skills").glob("*/SKILL.md")):
            text = md_path.read_text(encoding="utf-8")
            for raw in _SKILL_PATH_RE.findall(text):
                tok = raw.split(":", 1)[0].split("#", 1)[0].split("?", 1)[0]
                tok = tok.rstrip(".,;:)'\"`/")
                if (
                    any(ch in tok for ch in ("*", "<", ">", "..", "$"))
                    or any(ph in tok for ph in ("NN", "MM", "YYYY"))
                ):
                    continue
                is_brace = "{" in tok or "}" in tok
                candidates = _expand_simple_brace_path(tok) if is_brace else [tok]
                if not candidates:
                    continue
                for cand in candidates:
                    checked += 1
                    if is_brace:
                        brace_expanded_checked += 1
                    if cand in RUNTIME_GITIGNORED_PATHS:
                        self.assertIn(cand + "/", gitignore_text)
                        self.assertTrue((ROOT / cand).parent.exists(), f"Missing parent for {cand}")
                        continue
                    if not (ROOT / cand).exists():
                        missing.append(f"{md_path.relative_to(ROOT)} -> {cand} (from {raw!r})")

        self.assertGreater(checked, 100)
        self.assertGreater(brace_expanded_checked, 0)
        self.assertEqual(missing, [], "Referenced paths missing on disk:\n" + "\n".join(missing))

    def test_audit_layout_annotation_arrow_shaft_excluded(self) -> None:
        fig, ax = plt.subplots(figsize=(6.0, 4.0))
        try:
            ax.set_xlim(0.0, 1.0)
            ax.set_ylim(0.0, 1.0)
            ax.axis("off")
            ax.text(0.5, 0.5, "Center Label", ha="center", va="center", fontsize=10)
            ann = ax.annotate(
                "Source Note",
                xy=(0.9, 0.1),
                xytext=(0.1, 0.9),
                ha="left",
                va="top",
                fontsize=10,
                arrowprops={"arrowstyle": "->", "lw": 1.2},
            )
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()

            text_only_bb = afl._text_only_window_extent(ann, renderer)
            full_ann_bb = ann.get_window_extent(renderer)
            self.assertLess(float(text_only_bb.width), 0.5 * float(full_ann_bb.width))

            items = afl._collect_visible_texts(fig, renderer)
            findings, _ = afl._check_text_overlaps(fig, "fig_syn_arrow", "en", items)
            self.assertEqual(findings, [])
        finally:
            plt.close(fig)

    def test_audit_layout_annotation_check_xy_guard(self) -> None:
        fig, ax = plt.subplots(figsize=(4.0, 3.0))
        try:
            ax.axis("off")
            ann = ax.annotate("Guarded", xy=(0.8, 0.2), xytext=(0.2, 0.8), arrowprops={"arrowstyle": "->"})
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()

            with mock.patch.object(ann, "_check_xy", return_value=False):
                bb = afl._text_only_window_extent(ann, renderer)
            unit = Bbox.unit()
            self.assertEqual(
                (float(bb.x0), float(bb.y0), float(bb.x1), float(bb.y1)),
                (float(unit.x0), float(unit.y0), float(unit.x1), float(unit.y1)),
            )
        finally:
            plt.close(fig)

    def test_audit_layout_font_floor_warn_vs_strict_error(self) -> None:
        fig, ax = plt.subplots(figsize=(13.0, 4.0))
        try:
            ax.axis("off")
            ax.text(0.5, 0.5, "Tiny Wide Label", ha="center", va="center", fontsize=7.0)
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            items = afl._collect_visible_texts(fig, renderer)

            default_findings = afl._check_effective_font_floor(
                fig, "fig_wide", "en", items, strict_font_floor=False
            )
            self.assertTrue(default_findings)
            self.assertTrue(all(f.category == "FONT-FLOOR" and f.severity == "WARN" for f in default_findings))
            self.assertEqual([f for f in default_findings if f.severity == "ERROR"], [])

            strict_findings = afl._check_effective_font_floor(
                fig, "fig_wide", "en", items, strict_font_floor=True
            )
            self.assertTrue(
                any(f.category == "FONT-FLOOR" and f.severity == "ERROR" for f in strict_findings)
            )
        finally:
            plt.close(fig)

    def test_audit_layout_catches_real_text_overlap_and_box_overflow(self) -> None:
        fig, ax = plt.subplots(figsize=(6.0, 4.0))
        try:
            ax.set_xlim(0.0, 1.0)
            ax.set_ylim(0.0, 1.0)
            ax.axis("off")
            ax.text(0.25, 0.78, "Overlapping Alpha", ha="center", va="center", fontsize=11)
            ax.text(0.25, 0.78, "Overlapping Beta", ha="center", va="center", fontsize=11)
            box = FancyBboxPatch(
                (0.42, 0.22),
                0.12,
                0.12,
                boxstyle="round,pad=0.01",
                facecolor="#eef4ff",
                edgecolor="#1e3a8a",
                linewidth=1.0,
                zorder=1,
            )
            ax.add_patch(box)
            ax.text(
                0.48,
                0.28,
                "Deliberately Much Wider Than Enclosing Box",
                ha="center",
                va="center",
                fontsize=11,
                zorder=2,
            )
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            items = afl._collect_visible_texts(fig, renderer)

            overlap_findings, _ = afl._check_text_overlaps(fig, "fig_syn_err", "en", items)
            self.assertTrue(
                any(f.category == "TEXT-OVERLAP" and f.severity == "ERROR" for f in overlap_findings),
                f"Expected TEXT-OVERLAP:ERROR, got {overlap_findings}",
            )

            box_findings = afl._check_2d_box_containment(
                fig, renderer, "fig_syn_err", "en", is_concept=True, items=items
            )
            self.assertTrue(
                any(f.category == "BOX-OVERFLOW" and f.severity == "ERROR" for f in box_findings),
                f"Expected BOX-OVERFLOW:ERROR, got {box_findings}",
            )
        finally:
            plt.close(fig)

    def test_stage_pages_guides_inject_english_anchors_and_rewrite_en_links(self) -> None:
        for stem in ("audio-listening", "evidence-review", "replay-duplex", "glossary"):
            self.assertIn(stem, stage_pages.GUIDES)

        for stem in ("audio-listening", "replay-duplex", "glossary"):
            md = (ROOT / "docs" / f"{stem}.md").read_text(encoding="utf-8")
            rendered = stage_pages.rewrite_guide_body(render_markdown(md))
            self.assertTrue(
                '<h2 id="english">English</h2>' in rendered,
                f"Missing '<h2 id=\"english\">English</h2>' anchor in rendered docs/{stem}.md",
            )

        from scripts.manifest_utils import chapter_by_id, chapter_section_prefix, load_manifest
        app_a = chapter_by_id("appendix_a", load_manifest())
        app_a_sec = chapter_section_prefix(app_a)
        sample_html = (
            f'<a href="../chapters_en/{app_a["file"]}#sec-{app_a_sec}-3">App A</a>'
            '<a href="../codes/chapters/ch00/research_en/05_exercises_audio_and_labs.md">HB-05</a>'
        )
        rewritten = stage_pages.rewrite_guide_body(sample_html)
        self.assertIn(f'href="../site_en/{app_a["html"]}#sec-{app_a_sec}-3"', rewritten)
        self.assertIn('href="../site_en/research/05_exercises_audio_and_labs.html"', rewritten)

        for rel in ("docs/glossary.md#english", "docs/audio-listening.md#english"):
            self.assertEqual(
                stage_pages.guide_links(f'<a href="{rel}">EN</a>'),
                f'<a href="{rel.replace(".md#", ".html#")}">EN</a>',
            )

    def test_stage_pages_patterns_all_match_existing_files(self) -> None:
        patterns = _extract_stage_patterns()
        self.assertGreaterEqual(len(patterns), 30)
        for required_pattern in (
            "dist/PDF_MANIFEST.json",
            "ecosystem/*.md",
            "docs/extensions/*.md",
            "figures/papers/MANIFEST.json",
            "assets/audio/real_bench/MANIFEST_REAL.json",
            "assets/audio/real_bench/audio_peaks_opus.json",
        ):
            self.assertIn(required_pattern, patterns)
        unmatched: list[str] = []
        for pattern in patterns:
            matches = [
                p for p in ROOT.glob(pattern)
                if not {"__pycache__", "_downloads"}.intersection(p.parts)
            ]
            if not matches:
                unmatched.append(pattern)
        self.assertEqual(unmatched, [], f"Stage patterns matching zero files: {unmatched}")

    def test_stage_pages_pdf_manifest_validation_local_and_release_modes(self) -> None:
        from scripts.manifest_utils import load_manifest

        manifest = load_manifest()
        live_errors: list[str] = []
        stage_pages._validate_staged_pdf_manifest(ROOT, live_errors, book_manifest=manifest)
        self.assertEqual(live_errors, [], f"Live dist/PDF_MANIFEST.json failed validation: {live_errors}")

        with TemporaryDirectory() as tmp:
            bundle = Path(tmp)
            (bundle / "dist").mkdir(parents=True)
            synth_manifest = {
                "pdf_delivery_mode": "release-manifest",
                "v2_architecture": {"pdf_volumes": {"vol1_core": {"chapters": ["ch00"]}}},
            }
            pdf_manifest = {
                "schema_version": "3.0",
                "mode": "release-manifest",
                "count": 2,
                "volumes": [
                    {"file": "omni-lm-tutorial-vol1.pdf", "lang": "zh", "volume": "vol1_core", "sha256": "a" * 64},
                    {"file": "omni-lm-tutorial-en-vol1.pdf", "lang": "en", "volume": "vol1_core", "sha256": "b" * 64},
                ],
            }
            (bundle / "dist" / "PDF_MANIFEST.json").write_text(json.dumps(pdf_manifest), encoding="utf-8")

            # release-manifest mode passes without local .pdf files on disk
            errs_rel: list[str] = []
            stage_pages._validate_staged_pdf_manifest(bundle, errs_rel, book_manifest=synth_manifest)
            self.assertEqual(errs_rel, [])

            # local mode rejects missing local .pdf files declared in PDF_MANIFEST.json
            synth_local = dict(synth_manifest, pdf_delivery_mode="local")
            errs_local: list[str] = []
            stage_pages._validate_staged_pdf_manifest(bundle, errs_local, book_manifest=synth_local)
            self.assertTrue(
                any("Missing local staged PDF" in e for e in errs_local),
                f"Expected missing local PDF error, got {errs_local}",
            )

            # Negative checks: tampered sha256 or missing volume fails strictly even under v4 zh_rewrite,
            # and bilingual_release rejects a v3-only PDF_MANIFEST.json when v4 is active.
            tampered = json.loads(json.dumps(pdf_manifest))
            tampered["volumes"][0]["sha256"] = "not-a-valid-sha"
            (bundle / "dist" / "PDF_MANIFEST.json").write_text(json.dumps(tampered), encoding="utf-8")
            errs_sha: list[str] = []
            stage_pages._validate_staged_pdf_manifest(bundle, errs_sha, book_manifest=synth_manifest)
            self.assertTrue(
                any("invalid sha256" in e for e in errs_sha),
                f"Expected invalid sha256 error, got {errs_sha}",
            )

            if manifest.get("workflow_stage") == "zh_rewrite" and (manifest.get("v4_architecture") or {}).get("active"):
                bilingual_manifest = json.loads(json.dumps(manifest))
                bilingual_manifest["workflow_stage"] = "bilingual_release"
                errs_bilingual: list[str] = []
                stage_pages._validate_staged_pdf_manifest(ROOT, errs_bilingual, book_manifest=bilingual_manifest)
                self.assertTrue(
                    any("missing expected volume entries" in e for e in errs_bilingual),
                    f"Expected v4 volume mismatch under bilingual_release, got {errs_bilingual}",
                )

    def test_staged_lint_runs_in_isolation(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for pattern in _extract_stage_patterns():
                if not pattern.endswith(".py") and pattern != "scripts/book_manifest.json":
                    continue
                for path in ROOT.glob(pattern):
                    rel = path.relative_to(ROOT)
                    if "_downloads" in rel.parts or "__pycache__" in rel.parts:
                        continue
                    (root / rel).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(path, root / rel)
            self.assertFalse((root / "scripts/quality_check.py").exists())
            (root / "lesson.md").write_text("# Lesson\n", encoding="utf-8")
            result = subprocess.run(
                [sys.executable, "-B", "-I", "scripts/style_lint.py", "--strict", "--en", "lesson.md"],
                cwd=root, capture_output=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn(b"lesson.md", result.stdout)

    def test_glossary_has_151_unique_numbered_terms_and_valid_az_index(self) -> None:
        """Glossary entries must be contiguously numbered 001..N with N >= 151 and sorted A-Z index."""
        text = (ROOT / "docs/glossary.md").read_text(encoding="utf-8")
        nums = re.findall(r"^\|\s*`(\d{3,})`\s*\|", text, re.M)
        self.assertGreaterEqual(len(nums), 151, f"Expected >= 151 glossary terms, found {len(nums)}")
        self.assertEqual(
            nums,
            [f"{i:03d}" for i in range(1, len(nums) + 1)],
            "Glossary term numbers must be strictly contiguous 001..N without gaps or duplicates",
        )
        self.assertTrue(
            bool(re.search(r"(?m)^##\s+English\s*$", text)),
            "Missing '## English' section heading in docs/glossary.md",
        )

        match = re.search(
            r"##\s+常用英文缩写 A–Z 速查索引\s*(.+?)(?=\n<a id=\"group-1\">|\n##\s)",
            text,
            re.S,
        )
        self.assertIsNotNone(match, "Could not locate A-Z index section in docs/glossary.md")
        rows = [
            line for line in match.group(1).splitlines()
            if line.startswith("|") and not line.startswith("| 英文") and not line.startswith("|---")
        ]
        self.assertGreater(len(rows), 50)
        keys = [
            row.split("|")[1].replace("**", "").replace("`", "").replace("–", "-").strip().lower()
            for row in rows
        ]
        for idx in range(len(keys) - 1):
            self.assertLess(
                keys[idx],
                keys[idx + 1],
                f"A-Z index out of order at row {idx}: {keys[idx]!r} >= {keys[idx + 1]!r}",
            )

    def test_agents_and_docs_index_all_six_workspace_skills(self) -> None:
        for rel in ("AGENTS.md", "AGENTS_EN.md", "docs/README.md"):
            content = (ROOT / rel).read_text(encoding="utf-8")
            for skill in sorted(EXPECTED_SKILLS):
                with self.subTest(doc=rel, skill=skill):
                    self.assertIn(skill, content)

    def test_audit_layout_circle_container_overflow_and_geometric_circle_exemption(self) -> None:
        fig, ax = plt.subplots(figsize=(8.0, 4.0), dpi=100)
        try:
            ax.set_xlim(0.0, 1.0)
            ax.set_ylim(0.0, 1.0)
            ax.set_aspect("equal")
            ax.axis("off")

            c_overflow = Circle(
                (0.25, 0.5), 0.08, facecolor="#eef4ff", edgecolor="#1e3a8a", lw=1.2, zorder=1
            )
            c_fit = Circle(
                (0.55, 0.5), 0.14, facecolor="#eef4ff", edgecolor="#1e3a8a", lw=1.2, zorder=1
            )
            c_hollow = Circle(
                (0.82, 0.5), 0.06, fill=False, edgecolor="#1e3a8a", ls="--", lw=1.0, zorder=1
            )
            for patch in (c_overflow, c_fit, c_hollow):
                ax.add_patch(patch)

            ax.text(
                0.25, 0.5, "Wide Label Overflowing Circle",
                ha="center", va="center", fontsize=9.0, zorder=2,
            )
            ax.text(0.55, 0.5, "OK", ha="center", va="center", fontsize=9.0, zorder=2)
            ax.text(
                0.82, 0.5, "Orbit Reference Ring",
                ha="center", va="center", fontsize=9.0, zorder=2,
            )

            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            containers = afl._collect_container_patches(fig, renderer, is_concept=True)
            container_patches = [p for p, _bb in containers]
            self.assertIn(c_overflow, container_patches)
            self.assertIn(c_fit, container_patches)
            self.assertNotIn(c_hollow, container_patches)

            items = afl._collect_visible_texts(fig, renderer)
            findings = afl._check_2d_box_containment(
                fig, renderer, "fig999_concept_circle.png", "en", is_concept=True, items=items
            )
            details = "\n".join(f.detail for f in findings if f.category == "BOX-OVERFLOW" and f.severity == "ERROR")
            self.assertIn("Wide Label Overflowing Circle", details)
            self.assertIn("Circle", details)
            self.assertNotIn("'OK'", details)
            self.assertNotIn("Orbit Reference Ring", details)
        finally:
            plt.close(fig)

    def test_audit_layout_circle_chord_overflow_caught_inside_bounding_square(self) -> None:
        fig, ax = plt.subplots(figsize=(6.0, 6.0), dpi=100)
        try:
            ax.set_xlim(0.0, 1.0)
            ax.set_ylim(0.0, 1.0)
            ax.set_aspect("equal")
            ax.axis("off")

            circle = Circle(
                (0.5, 0.5), 0.30, facecolor="#eef4ff", edgecolor="#1e3a8a", lw=1.2, zorder=1
            )
            ax.add_patch(circle)
            txt = ax.text(
                0.5, 0.5, "Wide Chord Overflow Label",
                ha="center", va="center", fontsize=11.0, zorder=2,
            )

            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            cb = circle.get_window_extent(renderer)
            tb0 = txt.get_window_extent(renderer)
            ccx = 0.5 * (float(cb.x0) + float(cb.x1))
            ccy = 0.5 * (float(cb.y0) + float(cb.y1))
            r_px = 0.5 * min(float(cb.width), float(cb.height))
            target_y1_px = ccy + 0.82 * r_px
            target_cy_px = target_y1_px - 0.5 * float(tb0.height)
            _, target_cy_data = ax.transData.inverted().transform((ccx, target_cy_px))
            txt.set_position((0.5, target_cy_data))

            fig.canvas.draw()
            tb = txt.get_window_extent(renderer)
            dy = abs(float(tb.y1) - ccy)
            chord_half_w = math.sqrt(max(r_px**2 - dy**2, 0.0))
            dx_max = max(ccx - float(tb.x0), float(tb.x1) - ccx)

            self.assertGreater(float(tb.x0), float(cb.x0))
            self.assertLess(float(tb.x1), float(cb.x1))
            self.assertGreater(dx_max - chord_half_w, 4.0)

            items = afl._collect_visible_texts(fig, renderer)
            findings = afl._check_2d_box_containment(
                fig, renderer, "fig998_concept_chord.png", "en", is_concept=True, items=items
            )
            self.assertTrue(
                any(
                    f.category == "BOX-OVERFLOW"
                    and f.severity == "ERROR"
                    and "Wide Chord Overflow Label" in f.detail
                    for f in findings
                ),
                f"Expected chord BOX-OVERFLOW, got {findings}",
            )
        finally:
            plt.close(fig)

    def test_audit_layout_adjacent_xtick_overlap_and_crowding(self) -> None:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.0, 3.2), dpi=100)
        try:
            for ax in (ax1, ax2):
                ax.set_xlim(-0.5, 2.5)
                ax.set_ylim(0.0, 1.0)
                ax.set_xticks([0.0, 1.0])
                ax.set_xticklabels(["Epoch 100", "Epoch 200"], fontsize=9.0)

            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()

            def _set_exact_ox(ax: plt.Axes, target_ox_px: float) -> tuple[float, float]:
                t0, t1 = ax.get_xticklabels()
                b0 = t0.get_window_extent(renderer)
                b1 = t1.get_window_extent(renderer)
                px_per_unit = (
                    ax.transData.transform((1.0, 0.0))[0]
                    - ax.transData.transform((0.0, 0.0))[0]
                )
                desired_center_dist_px = 0.5 * (float(b0.width) + float(b1.width)) - target_ox_px
                x2 = desired_center_dist_px / px_per_unit
                ax.set_xticks([0.0, x2])
                ax.set_xticklabels(["Epoch 100", "Epoch 200"], fontsize=9.0)
                fig.canvas.draw()
                t0_a, t1_a = ax.get_xticklabels()
                ba0 = t0_a.get_window_extent(renderer)
                ba1 = t1_a.get_window_extent(renderer)
                ox, oy = afl._overlap_xy(ba0, ba1)
                min_area = min(afl._bbox_area(ba0), afl._bbox_area(ba1))
                ratio = (max(ox, 0.0) * max(oy, 0.0)) / max(min_area, 1e-6)
                return ox, ratio

            ox1, ratio1 = _set_exact_ox(ax1, 2.5)
            ox2, _ = _set_exact_ox(ax2, -1.2)
            self.assertGreater(ox1, 0.5)
            self.assertLess(ox1, 4.0)
            self.assertLess(ratio1, 0.15)
            self.assertGreaterEqual(ox2, -2.5)
            self.assertLessEqual(ox2, 0.0)

            items = afl._collect_visible_texts(fig, renderer)
            default_findings, _ = afl._check_text_overlaps(
                fig, "fig997_ticks.png", "en", items, strict_crowding=False
            )
            strict_findings, _ = afl._check_text_overlaps(
                fig, "fig997_ticks.png", "en", items, strict_crowding=True
            )
            self.assertTrue(
                any(f.category == "TICK-OVERLAP" and f.severity == "ERROR" for f in default_findings),
                f"Expected TICK-OVERLAP:ERROR, got {default_findings}",
            )
            self.assertTrue(
                any(f.category == "TICK-CROWDING" and f.severity == "WARN" for f in default_findings),
                f"Expected TICK-CROWDING:WARN, got {default_findings}",
            )
            self.assertTrue(
                any(f.category == "TICK-CROWDING" and f.severity == "ERROR" for f in strict_findings),
                f"Expected TICK-CROWDING:ERROR under strict_crowding, got {strict_findings}",
            )
        finally:
            plt.close(fig)

    def test_audit_layout_quant_in_bar_overflow_and_axes_clipped_text(self) -> None:
        fig, ax = plt.subplots(figsize=(6.0, 3.2), dpi=100)
        try:
            ax.set_xlim(0.0, 1.0)
            ax.set_ylim(-0.6, 1.6)
            ax.barh([0], [0.22], height=0.35, color="#93c5fd")
            ax.text(0.11, 0.0, "Shared Latent Rollout", ha="center", va="center", fontsize=9.0)

            ax.barh([1], [0.55], height=0.35, color="#93c5fd")
            ax.text(0.58, 1.0, "6.7", ha="left", va="center", fontsize=9.0)

            clipped = ax.text(
                0.96, 1.35, "Clipped Right Annotation",
                transform=ax.transData, clip_on=True, ha="left", va="center", fontsize=10.0,
            )

            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            ax_bb = ax.get_window_extent(renderer)
            clip_bb = clipped.get_window_extent(renderer)
            self.assertGreater(float(clip_bb.x1) - float(ax_bb.x1), 5.0)

            items = afl._collect_visible_texts(fig, renderer)
            box_findings = afl._check_2d_box_containment(
                fig, renderer, "fig996_ch09_quant.png", "en", is_concept=False, items=items
            )
            box_details = "\n".join(
                f.detail for f in box_findings if f.category == "BOX-OVERFLOW" and f.severity == "ERROR"
            )
            self.assertIn("Shared Latent Rollout", box_details)
            self.assertNotIn("'6.7'", box_details)

            audit_findings = afl._audit_rendered_figure(fig, "fig996_ch09_quant.png", "en")
            self.assertTrue(
                any(
                    f.category == "TEXT-CLIPPED"
                    and f.severity == "ERROR"
                    and "Clipped Right Annotation" in f.detail
                    for f in audit_findings
                ),
                f"Expected TEXT-CLIPPED:ERROR, got {audit_findings}",
            )
        finally:
            plt.close(fig)

    def test_audit_layout_rotated_ellipse_ytick_crowding_and_minus45_oblique(self) -> None:
        # 1. Rotated Ellipse(angle=45): horizontal text strictly inside axis-aligned outer bbox
        # yet poking past the 45-deg minor axis must trigger BOX-OVERFLOW, whereas short "OK" fits.
        fig1, ax1 = plt.subplots(figsize=(6.0, 6.0), dpi=100)
        try:
            ax1.set_xlim(0.0, 1.0)
            ax1.set_ylim(0.0, 1.0)
            ax1.set_aspect("equal")
            ax1.axis("off")
            rot_ov = Ellipse(
                (0.32, 0.55), width=0.46, height=0.12, angle=45.0,
                facecolor="#eef4ff", edgecolor="#1e3a8a", lw=1.2, zorder=1,
            )
            rot_ok = Ellipse(
                (0.75, 0.35), width=0.36, height=0.18, angle=45.0,
                facecolor="#eef4ff", edgecolor="#1e3a8a", lw=1.2, zorder=1,
            )
            ax1.add_patch(rot_ov)
            ax1.add_patch(rot_ok)
            t_ov = ax1.text(0.32, 0.55, "Rotated Overflow", ha="center", va="center", fontsize=10.0, zorder=2)
            ax1.text(0.75, 0.35, "OK", ha="center", va="center", fontsize=9.0, zorder=2)

            fig1.canvas.draw()
            r1 = fig1.canvas.get_renderer()
            eb = rot_ov.get_window_extent(r1)
            tb = t_ov.get_window_extent(r1)
            # Outer axis-aligned bbox encloses the text horizontally, so naive AABB check would miss it:
            self.assertGreater(float(tb.x0), float(eb.x0))
            self.assertLess(float(tb.x1), float(eb.x1))

            items1 = afl._collect_visible_texts(fig1, r1)
            findings1 = afl._check_2d_box_containment(
                fig1, r1, "fig995_concept_rot.png", "en", is_concept=True, items=items1
            )
            details1 = "\n".join(f.detail for f in findings1 if f.category == "BOX-OVERFLOW")
            self.assertIn("Rotated Overflow", details1)
            self.assertNotIn("'OK'", details1)
        finally:
            plt.close(fig1)

        # 2. Adjacent ytick overlap/crowding + parallel -45 deg (135 deg) oblique label exemption
        fig2, (axa, axb) = plt.subplots(1, 2, figsize=(8.0, 4.0), dpi=100)
        try:
            axa.set_xlim(0.0, 1.0)
            axa.set_ylim(0.0, 1.0)
            axa.set_yticks([0.50, 0.515])
            axa.set_yticklabels(["Layer 10", "Layer 20"], fontsize=10.0)

            axb.set_xlim(0.0, 1.0)
            axb.set_ylim(0.0, 1.0)
            axb.axis("off")
            # Parallel -45 deg labels displaced horizontally so their AABBs overlap at corners
            # while perpendicular baseline separation exceeds 1.5x line height (clean, non-colliding).
            axb.text(0.35, 0.50, "LongRotatedTickAlpha", rotation=-45.0, ha="center", va="center", fontsize=10.0)
            axb.text(0.49, 0.50, "LongRotatedTickBeta", rotation=-45.0, ha="center", va="center", fontsize=10.0)

            fig2.canvas.draw()
            r2 = fig2.canvas.get_renderer()
            items2 = afl._collect_visible_texts(fig2, r2)
            findings2, _ = afl._check_text_overlaps(fig2, "fig994_ytick_oblique.png", "en", items2)
            self.assertTrue(
                any(f.category == "TICK-OVERLAP" and "ytick:" in f.detail for f in findings2),
                f"Expected ytick TICK-OVERLAP, got {findings2}",
            )
            self.assertFalse(
                any("LongRotatedTick" in f.detail for f in findings2),
                f"Unexpected false positive on clean -45 deg labels: {findings2}",
            )
        finally:
            plt.close(fig2)


if __name__ == "__main__":
    unittest.main()
