"""Unit tests for Phase 0 decoupled hard-vs-soft rules and prose thresholds in scripts.style_lint."""
from __future__ import annotations

import contextlib
import io
from pathlib import Path
import tempfile
import unittest

from scripts.style_lint import (
    EN_PROSE_WORD_LIMIT,
    EN_SINGLE_SENTENCE_WORD_LIMIT,
    HARD_CITATION_WALL_ARXIV,
    HARD_CITATION_WALL_YEARS,
    HARD_EN_PROSE_WORD_LIMIT,
    HARD_PAREN_CHAR_LIMIT,
    HARD_PROSE_CHAR_LIMIT,
    LintThresholds,
    PAREN_CHAR_LIMIT,
    PROSE_CHAR_LIMIT,
    SURVEY_WALL_CHAR_LIMIT,
    SURVEY_WALL_MIN_ARXIV,
    SURVEY_WALL_MIN_YEARS,
    lint_text,
    main,
)


def _zh_para(target_len: int) -> str:
    unit = "当我们第一次接触注意力机制时，可以把查询向量想象成读者提出的问题，而键向量则像是书架上的标签。"
    text = (unit * ((target_len // len(unit)) + 2))[: target_len - 1] + "。"
    assert len(text) == target_len
    return text


def _en_multi_sentence(word_count: int) -> str:
    sentences = [
        "When beginners first study attention layers, they often benefit from a concrete intuition before reading formulas.",
        "Think of each query vector as a specific question written on an index card during a careful library search.",
        "Every key vector acts like a catalog label that helps the reader estimate which passages might contain useful clues.",
        "After scoring the match between queries and keys, the model blends value vectors to produce a focused summary.",
        "Taking one calm step at a time makes matrix multiplication feel far less intimidating than dense shorthand.",
    ]
    words: list[str] = []
    idx = 0
    while len(words) < word_count:
        words.extend(sentences[idx % len(sentences)].split())
        idx += 1
    result = " ".join(words[:word_count])
    if not result.endswith("."):
        result = result.rstrip(",;:") + "."
    return result


def _en_single_sentence(word_count: int) -> str:
    lead = "Imagine"
    body = (
        "walking through a calm library where every shelf organizes related ideas by theme and context "
        "so that a curious learner can gradually compare evidence across chapters while keeping track "
        "of terminology and notation"
    )
    words = [lead] + body.split() * 15
    return " ".join(words[:word_count]).rstrip(".,;:") + "."


def _run_main(argv: list[str]) -> tuple[int, str]:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = main(argv)
    return rc, buf.getvalue()


class TestStyleLintThresholds(unittest.TestCase):
    def test_threshold_constants_contract(self) -> None:
        self.assertEqual(PROSE_CHAR_LIMIT, 580)
        self.assertEqual(HARD_PROSE_CHAR_LIMIT, 1200)
        self.assertEqual(EN_PROSE_WORD_LIMIT, 175)
        self.assertEqual(EN_SINGLE_SENTENCE_WORD_LIMIT, 110)
        self.assertEqual(HARD_EN_PROSE_WORD_LIMIT, 360)
        self.assertEqual(PAREN_CHAR_LIMIT, 120)
        self.assertEqual(HARD_PAREN_CHAR_LIMIT, 360)
        self.assertEqual(SURVEY_WALL_CHAR_LIMIT, 300)
        self.assertEqual(SURVEY_WALL_MIN_YEARS, 4)
        self.assertEqual(SURVEY_WALL_MIN_ARXIV, 5)
        self.assertEqual(HARD_CITATION_WALL_ARXIV, 8)
        self.assertEqual(HARD_CITATION_WALL_YEARS, 7)

    def test_patient_beginner_prose_bands_pass_without_warnings(self) -> None:
        # ZH 450 chars (above old 350 cap, within <= 580 target)
        rep_zh = lint_text(_zh_para(450), "chapters/01_test.md", english=False)
        self.assertEqual(rep_zh.hard_fails, [])
        self.assertNotIn("long_para", {f.rule for f in rep_zh.soft_warnings})

        # EN 145 words multi-sentence (above old 100 cap, within <= 175 target)
        rep_en = lint_text(_en_multi_sentence(145), "chapters_en/01_test.md", english=True)
        self.assertEqual(rep_en.hard_fails, [])
        self.assertNotIn("long_para", {f.rule for f in rep_en.soft_warnings})

        # EN 90 words single-sentence (above old 75 cap, within <= 110 target)
        rep_en_1s = lint_text(_en_single_sentence(90), "chapters_en/01_intuition.md", english=True)
        self.assertEqual(rep_en_1s.hard_fails, [])
        self.assertNotIn("long_para", {f.rule for f in rep_en_1s.soft_warnings})

        # ZH 95-char fullwidth parenthetical & EN 95-char ASCII parenthetical (above old 60 cap, <= 120)
        zh_gloss = ("这里用直观的语言解释为什么先把连续波形切成固定帧移的短窗再做频谱变换更稳定，" * 3)[:95]
        rep_zp = lint_text(f"我们先看短时谱（{zh_gloss}）。", "chapters/02_test.md", english=False)
        self.assertEqual(rep_zp.hard_fails, [])
        self.assertNotIn("long_paren", {f.rule for f in rep_zp.soft_warnings})

        en_gloss = "in plain words this converts each discrete acoustic token index into a dense vector lookup ok"
        rep_ep = lint_text(f"We start with an embedding table ({en_gloss}).", "chapters_en/02_test.md", english=True)
        self.assertEqual(rep_ep.hard_fails, [])
        self.assertNotIn("long_paren", {f.rule for f in rep_ep.soft_warnings})

    def test_soft_warnings_decoupled_from_strict_and_gated_by_fail_on_soft(self) -> None:
        zh_680 = _zh_para(680)
        long_gloss = ("这是一个用于解释概念细节但长度已经超过一百二十字建议上限的补充括号内容，" * 6)[:160]
        arxiv_5 = "2401.00001, 2401.00002, 2401.00003, 2401.00004, 2401.00005"
        text = (
            f"{zh_680}\n\n"
            f"这里给出详细补充（{long_gloss}）。\n\n"
            "嵌套括号示例（外层（内层）说明）。\n\n"
            "显然，严禁在实验中踩坑。\n\n"
            f"相关工作可以参考 {arxiv_5}。\n"
        )
        rep = lint_text(text, "ch03_soft.md", english=False)
        self.assertEqual(rep.hard_fails, [])
        for key in ("long_para", "long_paren", "nested_paren", "speedrun", "alarmist", "slang", "survey_wall"):
            self.assertEqual(rep.soft_counts[key], 1, msg=f"unexpected count for {key}: {rep.soft_counts}")

        with tempfile.TemporaryDirectory() as tmp:
            md_path = Path(tmp) / "ch03_soft.md"
            md_path.write_text(text, encoding="utf-8")
            rc_strict, out_strict = _run_main(["--strict", str(md_path)])
            self.assertEqual(rc_strict, 0)
            self.assertIn("soft editorial warning(s) recorded as telemetry", out_strict)

            rc_fail_soft, _ = _run_main(["--strict", "--fail-on-soft", str(md_path)])
            self.assertEqual(rc_fail_soft, 1)

            rc_budget_ok, _ = _run_main(["--max-soft-warnings", "7", str(md_path)])
            self.assertEqual(rc_budget_ok, 0)
            rc_budget_exceed, _ = _run_main(["--max-soft-warnings", "6", str(md_path)])
            self.assertEqual(rc_budget_exceed, 1)

    def test_en_soft_warnings_and_math_url_paren_immunity(self) -> None:
        long_math = "$(a_1 + b_1 + c_1 + d_1 + e_1 + f_1 + g_1 + h_1 + i_1 + j_1 + k_1 + l_1 + m_1 + n_1 + o_1 + p_1 + q_1)$"
        long_url = "https" + "://example.com/very/long/documentation/path/with/many/segments/that/exceeds/one/hundred/twenty/characters/easily/index.html"
        clean_en = f"Consider the identity {long_math} and consult [the official tutorial guide]({long_url})."
        rep_clean = lint_text(clean_en, "chapters_en/05_math.md", english=True)
        self.assertEqual(rep_clean.hard_fails, [])
        self.assertEqual(rep_clean.soft_counts["long_paren"], 0)

        long_en_paren = "this parenthetical remark keeps adding extra clauses that should really become a separate sentence " * 2
        rep_warn = lint_text(f"We measure latency ({long_en_paren.strip()}).", "chapters_en/05_paren.md", english=True)
        self.assertEqual(rep_warn.hard_fails, [])
        self.assertEqual(rep_warn.soft_counts["long_paren"], 1)

    def test_anti_garbage_and_citation_dump_hard_ceilings_block_strict(self) -> None:
        # 1. Extreme paragraph bloat (ZH > 1200 chars, EN > 360 words)
        rep_zh_mega = lint_text(_zh_para(1250), "mega_zh.md", english=False)
        self.assertIn("extreme_para_bloat", {f.rule for f in rep_zh_mega.hard_fails})

        rep_en_mega = lint_text(_en_multi_sentence(375), "mega_en.md", english=True)
        self.assertIn("extreme_para_bloat", {f.rule for f in rep_en_mega.hard_fails})

        # 2. Extreme parenthetical bloat (> 360 chars)
        mega_paren = ("这是一段失控的超长括号补充说明内容，" * 26)[:380]
        rep_paren_mega = lint_text(f"正文（{mega_paren}）。", "paren_mega.md", english=False)
        self.assertIn("extreme_paren_bloat", {f.rule for f in rep_paren_mega.hard_fails})

        # 3. True literature-dump walls (>= 8 unique arXiv IDs or >= 7 years in > 300 chars)
        arxiv_8 = ", ".join(f"2401.0000{i}" for i in range(1, 9))
        rep_arxiv_wall = lint_text(f"本段直接无解释堆砌八篇论文：{arxiv_8}。", "wall_arxiv.md", english=False)
        self.assertIn("citation_dump_wall", {f.rule for f in rep_arxiv_wall.hard_fails})

        years_7 = f"{_zh_para(310)} 相关演进横跨 2018、2019、2020、2021、2022、2023、2024 七个年份。"
        rep_year_wall = lint_text(years_7, "wall_years.md", english=False)
        self.assertIn("citation_dump_wall", {f.rule for f in rep_year_wall.hard_fails})

        # 4. Same 10 arXiv citations inside ## 参考文献 / ## References are masked (0 hard fails)
        refs = "\n".join(f"- Paper {i}: arXiv:2401.000{i:02d}v1" for i in range(1, 11))
        for heading in ("## 参考文献", "## References"):
            rep_refs = lint_text(f"# Title\n\n简短正文。\n\n{heading}\n\n{refs}\n", "refs.md")
            self.assertEqual(rep_refs.hard_fails, [])

        with tempfile.TemporaryDirectory() as tmp:
            wall_file = Path(tmp) / "wall.md"
            wall_file.write_text(f"无解释文献墙：{arxiv_8}。\n", encoding="utf-8")
            rc, _ = _run_main(["--strict", str(wall_file)])
            self.assertEqual(rc, 1)

    def test_configurable_thresholds_via_dataclass_manifest_and_cli(self) -> None:
        para_450 = _zh_para(450)
        rep_custom = lint_text(
            para_450,
            "custom.md",
            thresholds=LintThresholds(prose_char_limit=400),
        )
        self.assertEqual(rep_custom.soft_counts["long_para"], 1)

        rep_manifest = lint_text(
            para_450,
            "manifest_override.md",
            manifest={"style_lint": {"prose_char_limit": 420}},
        )
        self.assertEqual(rep_manifest.soft_counts["long_para"], 1)

        with tempfile.TemporaryDirectory() as tmp:
            md_path = Path(tmp) / "custom_cli.md"
            md_path.write_text(para_450, encoding="utf-8")
            rc_default, _ = _run_main(["--strict", "--fail-on-soft", str(md_path)])
            self.assertEqual(rc_default, 0)
            rc_custom, _ = _run_main(["--strict", "--fail-on-soft", "--max-zh-chars", "400", str(md_path)])
            self.assertEqual(rc_custom, 1)

    def test_core_hard_rules_remain_hard_failures(self) -> None:
        cases = [
            ("deny.md", "# T\n\nSee SyncLLM arXiv:2409.15258 in prose.\n", "denylisted_arxiv"),
            ("acro.md", "# T\n\nEvaluating AudioSafe benchmark.\n", "retired_acronym"),
            ("todo.md", "# T\n\nThis section is TODO.\n", "placeholder_text"),
            ("sha.md", "# T\n\nCommit a1b2c3d4e5f60718293a4b5c6d7e8f9012345678 leaked.\n", "raw_git_sha"),
            ("leak.md", "# T\n\nInternal test_codes_ch01 leaked.\n", "layer3_harness_leak"),
            ("punct.md", "# T\n\n公式标点 $x + y，z = 1$。\n", "tex_cjk_punct"),
            ("n1.md", "# T\n\n第 $\\ell$ 层隐状态 $\\mathbf{H}^{(\\ell)}$。\n", "n1_layer_ell_collision"),
            ("n5.md", "# T\n\n采样（温度 $T=1.0$）。\n", "n5_bare_temp_or_cfg"),
            ("n6.md", "# T\n\n四通道 $[W, Y, Z, X]$ 与基频 $F_0$。\n", "n6_bare_foa_w_or_upper_f0"),
            ("n7.md", "# T\n\n模型显存 `<4 GB`。\n", "n7_decimal_memory_unit"),
            ("n8.md", "# T\n\n相对税率 $1 - \\text{保留率}$。\n", "n8_cjk_in_math"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for fname, content, expected_rule in cases:
                with self.subTest(rule=expected_rule):
                    p = Path(tmp) / fname
                    p.write_text(content, encoding="utf-8")
                    rep = lint_text(content, fname)
                    self.assertIn(expected_rule, {f.rule for f in rep.hard_fails})
                    rc_strict, _ = _run_main(["--strict", str(p)])
                    rc_plain, _ = _run_main([str(p)])
                    self.assertEqual(rc_strict, 1)
                    self.assertEqual(rc_plain, 1)

    def test_exact_soft_and_hard_boundaries_n_vs_n_plus_1(self) -> None:
        # ZH prose: 580 -> 0 soft, 581 -> 1 soft; 1200 -> 0 hard, 1201 -> 1 hard
        self.assertEqual(lint_text(_zh_para(580), "b.md").soft_counts["long_para"], 0)
        self.assertEqual(lint_text(_zh_para(581), "b.md").soft_counts["long_para"], 1)
        self.assertEqual(lint_text(_zh_para(1200), "b.md").hard_fails, [])
        self.assertIn("extreme_para_bloat", {f.rule for f in lint_text(_zh_para(1201), "b.md").hard_fails})

        # EN multi-sentence: 175 -> 0 soft, 176 -> 1 soft; 360 -> 0 hard, 361 -> 1 hard
        self.assertEqual(lint_text(_en_multi_sentence(175), "b.md", english=True).soft_counts["long_para"], 0)
        self.assertEqual(lint_text(_en_multi_sentence(176), "b.md", english=True).soft_counts["long_para"], 1)
        self.assertEqual(lint_text(_en_multi_sentence(360), "b.md", english=True).hard_fails, [])
        self.assertIn(
            "extreme_para_bloat",
            {f.rule for f in lint_text(_en_multi_sentence(361), "b.md", english=True).hard_fails},
        )

        # EN single-sentence: 110 -> 0 soft, 111 -> 1 soft
        self.assertEqual(lint_text(_en_single_sentence(110), "b.md", english=True).soft_counts["long_para"], 0)
        self.assertEqual(lint_text(_en_single_sentence(111), "b.md", english=True).soft_counts["long_para"], 1)

        # Parentheticals: 120 -> 0 soft, 121 -> 1 soft; 360 -> 0 hard, 361 -> 1 hard
        p120 = "甲" * 120
        p121 = "甲" * 121
        p360 = "甲" * 360
        p361 = "甲" * 361
        self.assertEqual(lint_text(f"正文（{p120}）。", "b.md").soft_counts["long_paren"], 0)
        self.assertEqual(lint_text(f"正文（{p121}）。", "b.md").soft_counts["long_paren"], 1)
        self.assertEqual(lint_text(f"正文（{p360}）。", "b.md").hard_fails, [])
        self.assertIn(
            "extreme_paren_bloat",
            {f.rule for f in lint_text(f"正文（{p361}）。", "b.md").hard_fails},
        )

    def test_balanced_paren_urls_inline_code_and_invalid_cli_or_thresholds(self) -> None:
        sha40 = "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678"
        wiki_url = "https" + "://en.wikipedia.org/wiki/Attention_(machine_learning)#" + sha40 + "_" + ("x" * 110)
        md_clean = (
            f"See [Attention overview]({wiki_url}) and inline code "
            "`F_0 = 120 Hz` plus `（外层（内层）代码括号）`.\n"
        )
        rep = lint_text(md_clean, "chapters_en/04_links.md", english=True)
        self.assertEqual(rep.hard_fails, [])
        self.assertEqual(rep.soft_counts["long_paren"], 0)
        self.assertEqual(rep.soft_counts["nested_paren"], 0)

        with self.assertRaises(ValueError):
            LintThresholds(prose_char_limit=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            LintThresholds(prose_char_limit=0)
        with self.assertRaises(ValueError):
            LintThresholds(prose_char_limit=1300, hard_prose_char_limit=1200)

        err_buf = io.StringIO()
        with contextlib.redirect_stderr(err_buf):
            rc_missing = main(["--strict", "/nonexistent/omni_missing_file.md"])
            rc_neg_budget = main(["--max-soft-warnings", "-1", __file__])
        self.assertEqual(rc_missing, 2)
        self.assertEqual(rc_neg_budget, 2)

    def test_run_portable_ci_wires_relocator_and_soft_style_flag(self) -> None:
        ci_src = (Path(__file__).resolve().parents[1] / "scripts" / "run_portable_ci.py").read_text(encoding="utf-8")
        self.assertIn("relocate_evidence_lines.py", ci_src)
        self.assertIn("--fail-on-soft-style", ci_src)
        self.assertIn("--fail-on-soft", ci_src)
        self.assertIn("--profile", ci_src)
        self.assertIn("audit_fact_preservation.py", ci_src)

    def test_pedagogy_telemetry_g1_g2_g5_g7_and_strict_chapters_promotion(self) -> None:
        # 1. Legacy chapter with G1/G2/G5/G7 issues emits non-blocking telemetry in default --strict mode,
        #    but becomes HARD FAIL when targeted via --strict-chapters.
        long_no_fig_prose = "\n\n".join(
            _zh_para(260) for _ in range(11)
        )  # > 2500 Han chars without any image/SVG
        dirty_chapter = (
            "# 示例章节\n\n"
            "🌐 **简体中文** ｜ [English](../chapters_en/03_demo.md)\n\n"
            "## 1. 核心公式 [★★ 进阶选读]\n\n"
            "💡 这里直接抛出公式且不给符号解释：\n\n"
            "$$\n"
            r"y_t = \alpha x_t + \beta \tag{3-1}"
            "\n$$\n\n"
            "接下来进入另一段纯叙述文字，没有任何变量说明。\n\n"
            f"{long_no_fig_prose}\n\n"
            "| 模型 | 说明 |\n"
            "|---|---|\n"
            "| **OpenAI Sora 2** | 现役旗舰视频模型 |\n"
            "| `tts-1` | 基础语音合成接口 |\n"
            "| `Qwen3-TTS-1.7B` | 开源语音合成模型（不得误报） |\n"
            "<details>\n"
            "<summary>历史归档：已停服接口</summary>\n\n"
            "| 接口 | 状态 |\n"
            "|---|---|\n"
            "| Hume EVI / Octave TTS / gpt-4o-mini-tts | 归档记录 |\n\n"
            "</details>\n"
        )

        rep_telem = lint_text(dirty_chapter, "chapters/03_demo.md", strict_pedagogy=False)
        self.assertEqual(rep_telem.hard_fails, [])
        self.assertEqual(rep_telem.pedagogy_telemetry["g1_total_formulas"], 1)
        self.assertEqual(rep_telem.pedagogy_telemetry["g1_explained_formulas"], 0)
        self.assertEqual(rep_telem.pedagogy_telemetry["g1_coverage_pct"], 0.0)
        self.assertGreater(rep_telem.pedagogy_telemetry["g2_max_no_figure_han"], 2500)
        self.assertEqual(rep_telem.pedagogy_telemetry["g2_wall_count"], 1)
        # Only 💡 counts; 🌐 and ★★ are exempt
        self.assertEqual(rep_telem.pedagogy_telemetry["g5_decorative_emoji"], 1)
        # Sora 2 and tts-1 in active table flagged (2 hits); Qwen3-TTS-1.7B and <details> rows ignored!
        self.assertEqual(rep_telem.pedagogy_telemetry["g7_eol_api_active_table"], 2)

        rep_strict = lint_text(dirty_chapter, "chapters/03_demo.md", strict_pedagogy=True)
        strict_rules = {f.rule for f in rep_strict.hard_fails}
        self.assertIn("g1_formula_symbol_coverage", strict_rules)
        self.assertIn("g2_no_figure_wall", strict_rules)
        self.assertIn("g5_decorative_emoji", strict_rules)
        self.assertIn("g7_eol_api_active_table", strict_rules)

        # CLI verification: normal --strict exits 0, --strict --strict-chapters exits 1
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "03_demo.md"
            p.write_text(dirty_chapter, encoding="utf-8")
            rc_telem, out_telem = _run_main(["--strict", str(p)])
            self.assertEqual(rc_telem, 0)
            self.assertIn("PEDAGOGY TELEMETRY (G1/G2/G5/G7)", out_telem)

            rc_no_telem, out_no_telem = _run_main(["--strict", "--no-pedagogy-telemetry", str(p)])
            self.assertEqual(rc_no_telem, 0)
            self.assertNotIn("PEDAGOGY TELEMETRY (G1/G2/G5/G7)", out_no_telem)

            rc_promoted, _ = _run_main(["--strict", "--strict-chapters", "03_demo.md", str(p)])
            self.assertEqual(rc_promoted, 1)

        # 2. Clean refactored chapter passes --strict-chapters with 0 hard fails
        clean_chapter = (
            "# 重构样板章\n\n"
            "🌐 **简体中文** ｜ [English](../chapters_en/03_clean.md)\n\n"
            "## 1. 核心公式 [★★ 进阶选读]\n\n"
            "$$\n"
            r"y_t = \alpha x_t + \beta \tag{3-1}"
            "\n$$\n\n"
            "> **符号速译**：$x_t$ 为输入帧特征，$\\alpha$ 为缩放增益，$\\beta$ 为偏置项。\n\n"
            "![图1 示意](../figures/fig01.svg)\n\n"
            "| 模型 | 说明 |\n"
            "|---|---|\n"
            "| `Qwen3-TTS-1.7B` | 开源流式 TTS |\n"
        )
        rep_clean = lint_text(clean_chapter, "chapters/03_clean.md", strict_pedagogy=True)
        self.assertEqual(rep_clean.hard_fails, [])
        self.assertEqual(rep_clean.pedagogy_telemetry["g1_coverage_pct"], 100.0)
        self.assertEqual(rep_clean.pedagogy_telemetry["g5_decorative_emoji"], 0)
        self.assertEqual(rep_clean.pedagogy_telemetry["g7_eol_api_active_table"], 0)


if __name__ == "__main__":
    unittest.main()
