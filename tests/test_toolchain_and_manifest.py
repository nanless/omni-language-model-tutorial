"""Toolchain contract tests: style_lint denylist, bloat cap, manifest, and lockfile."""
from __future__ import annotations

from fnmatch import fnmatchcase
from pathlib import Path
import tomllib
import unittest

from scripts.manifest_utils import authored_chapters, load_manifest, quality_floors, validate_chapter_code_pkg
from scripts.style_lint import lint_text


class TestPhase0Toolchain(unittest.TestCase):
    def test_package_discovery_excludes_local_checkouts(self):
        config = tomllib.loads((Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8"))
        find = config["tool"]["setuptools"]["packages"]["find"]

        def selected(package):
            return any(fnmatchcase(package, p) for p in find["include"]) and not any(
                fnmatchcase(package, p) for p in find.get("exclude", ())
            )

        for base in ("codes.chapters.ch00.upstream._downloads", "codes.vendor"):
            self.assertFalse(selected(base))
            self.assertFalse(selected(base + ".c1-01-moshi.synthetic_only"))
        self.assertTrue(selected("codes.chapters.ch00.upstream"))
        self.assertTrue(selected("codes.chapters.ch00.core"))

    def test_denylisted_arxiv_blocked_even_in_references(self):
        sample = "# Test\n\n## 参考文献\n\n- SyncLLM arXiv:2409.15258\n"
        rep = lint_text(sample, "test.md")
        rules = [f.rule for f in rep.hard_fails]
        self.assertIn("denylisted_arxiv", rules)

    def test_retired_acronym_and_placeholder_blocked(self):
        sample = "# Test\n\nEvaluating AudioSafe benchmark (TODO).\n"
        rep = lint_text(sample, "test.md")
        rules = {f.rule for f in rep.hard_fails}
        self.assertIn("retired_acronym", rules)
        self.assertIn("placeholder_text", rules)

    def test_chapter_bloat_hard_cap(self):
        oversized = "# Big\n\n" + ("a" * (255 * 1024))
        rep = lint_text(oversized, "big.md")
        self.assertIn("chapter_bloat_cap", {f.rule for f in rep.hard_fails})

    def test_tex_chinese_punctuation_blocked(self):
        sample = "# Math\n\n测试公式 $x + y，z = 1$。\n"
        rep = lint_text(sample, "math.md")
        self.assertIn("tex_cjk_punct", {f.rule for f in rep.hard_fails})

    def test_manifest_has_25_chapters_and_8_handbooks(self):
        repo_root = Path(__file__).resolve().parents[1]
        m = load_manifest()
        chapters = authored_chapters(m)
        self.assertEqual(len(chapters), len(m["chapters"]))
        self.assertIn(len(chapters), (25, 26))
        self.assertGreaterEqual(len(chapters), quality_floors(m)["min_chapters"])
        self.assertEqual(len(list((repo_root / "chapters").glob("*.md"))), len(chapters))
        self.assertEqual(len(list((repo_root / "chapters_en").glob("*.md"))), len(chapters))
        for ch in chapters:
            pkg = validate_chapter_code_pkg(ch, root=repo_root)
            if ch["id"] == "overview":
                self.assertIsNone(pkg)
            else:
                self.assertIsNotNone(pkg)
        self.assertEqual(len(m["research_handbooks"]), 8)
        self.assertEqual(len(m["browser_labs"]), 6)



    def test_appendix_a_notation_rules_n1_n5_n6_n7_n8_enforced(self):
        # N1: \ell misused as network layer index
        r_n1 = lint_text("# T\n\n设第 $\\ell$ 层隐状态为 $\\mathbf{H}^{(\\ell)}$。\n", "n1.md")
        self.assertIn("n1_layer_ell_collision", {f.rule for f in r_n1.hard_fails})
        # Valid STFT frame \ell must pass
        r_n1_ok = lint_text("# T\n\n短时谱帧 $X[k, \\ell]$ 与层号 $l \\in \\{1,\\dots,L_{\\mathrm{lyr}}\\}$。\n", "n1_ok.md")
        self.assertNotIn("n1_layer_ell_collision", {f.rule for f in r_n1_ok.hard_fails})

        # N5: bare temperature T or bare CFG w
        r_n5 = lint_text("# T\n\n采样（温度 $T=1.0$）且当 $w_1 = w_2 = w$ 时退化。\n", "n5.md")
        self.assertIn("n5_bare_temp_or_cfg", {f.rule for f in r_n5.hard_fails})

        # N6: bare [W, Y, Z, X] FOA channel or uppercase $F_0$
        r_n6 = lint_text("# T\n\n四通道 $[W, Y, Z, X]$ 与基频 $F_0$。\n", "n6.md")
        self.assertIn("n6_bare_foa_w_or_upper_f0", {f.rule for f in r_n6.hard_fails})

        # N7: unannotated decimal GB/MB memory vs valid GiB/bandwidth/GB 45438
        r_n7_bad = lint_text("# T\n\n模型显存 `<4 GB` 且权重 `8 MB`。\n", "n7_bad.md")
        self.assertIn("n7_decimal_memory_unit", {f.rule for f in r_n7_bad.hard_fails})
        r_n7_ok = lint_text("# T\n\n显存 `3.7 GiB`（论文 `4 GB`），带宽 `1,200 MB/s`，符合 `GB 45438-2025`。\n", "n7_ok.md")
        self.assertNotIn("n7_decimal_memory_unit", {f.rule for f in r_n7_ok.hard_fails})
        r_n6_prose_f0_ok = lint_text("# T\n\n术语 F0 轨迹与界面指标 `F0=26.9%` 及 $[W_{\\mathrm{FOA}}, Y, Z, X]$。\n", "n6_ok.md")
        self.assertNotIn("n6_bare_foa_w_or_upper_f0", {f.rule for f in r_n6_prose_f0_ok.hard_fails})
        r_n7_deploy_ok = lint_text("# T\n\n| 组件 | `vision.cpp`（87.7 KB） | `Smart-Turn v3`（8 MB ONNX） |\n", "n7_deploy_ok.md")
        self.assertNotIn("n7_decimal_memory_unit", {f.rule for f in r_n7_deploy_ok.hard_fails})

        # N8: CJK inside math mode or obsolete \rm
        r_n8_cjk = lint_text("# T\n\n相对税率 $1 - \\text{保留率}$。\n", "n8_cjk.md")
        self.assertIn("n8_cjk_in_math", {f.rule for f in r_n8_cjk.hard_fails})
        r_n8_rm = lint_text("# T\n\n旧写法 $x_{\\rm mel} = 1$。\n", "n8_rm.md")
        self.assertIn("n8_obsolete_tex_rm", {f.rule for f in r_n8_rm.hard_fails})

    def test_appendix_exercise_modes_and_cli_aliases(self):
        from codes.chapters.ch00.cli_runner import ChapterCLI, ExerciseSpec

        m = load_manifest()
        by_id = {ch["id"]: ch for ch in m["chapters"]}
        self.assertEqual(by_id["appendix_a"]["exercise_mode"], "reference_lookup")
        self.assertEqual(by_id["appendix_b"]["exercise_mode"], "reference_triage")
        self.assertEqual(by_id["appendix_c"]["exercise_mode"], "proof_verification")

        cli = ChapterCLI(
            chapter_id="appendix_c",
            title_zh="附录 C",
            title_en="Appendix C",
            specs=(
                ExerciseSpec(
                    id="21.1",
                    aliases=("P21-01", "E22-01"),
                    tier=2,
                    title_zh="定理 1",
                    title_en="Theorem 1",
                    equations=("Eq. 22-1",),
                    epistemic="exact",
                    fn=lambda: {"ok": True},
                ),
            ),
        )
        self.assertEqual(cli.main(["--exercise", "P21-01", "--quiet"]), 0)
        self.assertEqual(cli.main(["--exercise", "E22-01", "--quiet"]), 0)


if __name__ == "__main__":
    unittest.main()
