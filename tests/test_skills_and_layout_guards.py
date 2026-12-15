"""Guardrail tests for workspace skills, figure layout auditing, Pages staging, and glossary integrity."""
from __future__ import annotations

import ast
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
from matplotlib.patches import FancyBboxPatch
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
    + r")[A-Za-z0-9_./*{}<>:@#?$%-]+)"
)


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
                self.assertTrue(fm.get("description", "").strip(), "Empty skill description")

    def test_all_workspace_skills_referenced_paths_exist(self) -> None:
        gitignore_text = (ROOT / ".gitignore").read_text(encoding="utf-8")
        missing: list[str] = []
        checked = 0
        for md_path in sorted((ROOT / ".agents/skills").glob("*/SKILL.md")):
            text = md_path.read_text(encoding="utf-8")
            for raw in _SKILL_PATH_RE.findall(text):
                tok = raw.split(":", 1)[0].split("#", 1)[0].split("?", 1)[0]
                tok = tok.rstrip(".,;:)'\"`/")
                if (
                    any(ch in tok for ch in ("*", "{", "}", "<", ">", "..", "$"))
                    or any(ph in tok for ph in ("NN", "MM", "YYYY"))
                ):
                    continue
                checked += 1
                if tok in RUNTIME_GITIGNORED_PATHS:
                    self.assertIn(tok + "/", gitignore_text)
                    self.assertTrue((ROOT / tok).parent.exists(), f"Missing parent for {tok}")
                    continue
                if not (ROOT / tok).exists():
                    missing.append(f"{md_path.relative_to(ROOT)} -> {tok} (from {raw!r})")

        self.assertGreater(checked, 100)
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
            # (a) Directly overlapping text labels
            ax.text(0.25, 0.78, "Overlapping Alpha", ha="center", va="center", fontsize=11)
            ax.text(0.25, 0.78, "Overlapping Beta", ha="center", va="center", fontsize=11)
            # (b) Long text overflowing a compact FancyBboxPatch container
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

        sample_html = (
            '<a href="../chapters_en/20_appendix-symbols-math.md#sec-20-3">App A</a>'
            '<a href="../codes/chapters/ch00/research_en/05_exercises_audio_and_labs.md">HB-05</a>'
        )
        rewritten = stage_pages.rewrite_guide_body(sample_html)
        self.assertIn('href="../site_en/20_appendix-symbols-math.html#sec-20-3"', rewritten)
        self.assertIn('href="../site_en/research/05_exercises_audio_and_labs.html"', rewritten)

        for rel in ("docs/glossary.md#english", "docs/audio-listening.md#english"):
            self.assertEqual(
                stage_pages.guide_links(f'<a href="{rel}">EN</a>'),
                f'<a href="{rel.replace(".md#", ".html#")}">EN</a>',
            )

    def test_stage_pages_patterns_all_match_existing_files(self) -> None:
        patterns = _extract_stage_patterns()
        self.assertGreaterEqual(len(patterns), 30)
        unmatched: list[str] = []
        for pattern in patterns:
            matches = [
                p for p in ROOT.glob(pattern)
                if not {"__pycache__", "_downloads"}.intersection(p.parts)
            ]
            if not matches:
                unmatched.append(pattern)
        self.assertEqual(unmatched, [], f"Stage patterns matching zero files: {unmatched}")

    def test_staged_lint_runs_in_isolation(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Reuse the publication inventory without copying media or rendering pages.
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
        text = (ROOT / "docs/glossary.md").read_text(encoding="utf-8")
        nums = re.findall(r"^\|\s*`(\d{3})`\s*\|", text, re.M)
        self.assertEqual(nums, [f"{i:03d}" for i in range(1, 152)])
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


if __name__ == "__main__":
    unittest.main()
