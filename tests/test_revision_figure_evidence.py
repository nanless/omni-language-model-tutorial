"""Static checks for the figure reading index. No plotting backend is loaded."""
import ast
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import figure_evidence as evidence


class FigureEvidenceTests(unittest.TestCase):
    def test_tone_and_language_alignment_labels_follow_the_moved_exercises(self):
        # In v2.0, hardcoded stale exercise IDs (E03-19/20, E04-19, E20-01/03) were deliberately scrubbed from
        # these figure titles/annotations so charts stay chapter-independent; assert zero hardcoded E-IDs remain.
        scripts = Path(__file__).resolve().parents[1] / "scripts"
        source = (scripts / "make_quant_part2.py").read_text(encoding="utf-8")
        functions = {node.name: node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef)}
        for name in (
            "make_fig80_ch18_tonal_f0_collapse",
            "make_fig80b_ch18_codeswitch_bpe_lal",
            "make_fig81_ch18_stutter_vad_and_clinical_confound",
        ):
            seen = set()
            for node in ast.walk(functions[name]):
                if not isinstance(node, ast.Constant) or not isinstance(node.value, str):
                    continue
                seen.update(re.findall(r"E\d{2}-\d{2}", node.value))
            self.assertEqual(seen, set(), f"{name} should not hardcode stale exercise IDs: {seen}")

    def test_loop_definitions_and_style_cues(self):
        fn = ast.parse("""
def draw(ax):
    t = arange(20)
    for factor, name in [(2, 'twice'), (3, 'thrice')]:
        y = factor * t
        ax.plot(t, y, label=name, marker='x', linewidth=2)
    ax.set_xlabel('time')
    ax.set_xticks([0, 10])
    draw_arrow(ax, start, end)
""").body[0]
        result = evidence.provenance(fn)
        chart, = result["series"]
        self.assertIn("factor", chart["loops"][0])
        self.assertIn("factor * t", chart["direct_definitions"]["y"][0])
        self.assertEqual(chart["style_cues"], {"marker": "'x'"})
        self.assertEqual(len(result["axes"]), 2)
        self.assertEqual(len(result["arrows"]), 1)
        self.assertFalse(evidence.review_line_styles(result))
        chart["style_cues"] = {}
        self.assertTrue(evidence.review_line_styles(result))

    def test_missing_svg_description(self):
        with TemporaryDirectory() as folder:
            bad = Path(folder) / "bad.svg"
            bad.write_text('<svg role="img" aria-labelledby="t d"><title id="t">Label</title></svg>')
            with self.assertRaisesRegex(ValueError, "description"):
                evidence.svg_record(bad)

    def test_stale_link_and_duplicate_note(self):
        content = evidence.INDEX.read_text(encoding="utf-8")
        first = next(line for line in content.splitlines() if line.startswith("| 0 |"))
        with TemporaryDirectory() as folder:
            bad = Path(folder) / "index.md"
            with patch.object(evidence, "INDEX", bad):
                bad.write_text(content.replace("../figures/fig00_", "../figures/fig01_", 1))
                with self.assertRaisesRegex(ValueError, "Stale index"):
                    evidence.read_notes()
                bad.write_text(content + "\n" + first + "\n")
                with self.assertRaisesRegex(ValueError, "Duplicate note"):
                    evidence.read_notes()
