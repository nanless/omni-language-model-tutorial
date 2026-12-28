#!/usr/bin/env python3
"""Unit and integration tests for Phase 1 v2 SSOT artifacts and English prose linter."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import manifest_utils, prose_lint_en, sync_ssot_artifacts

PYTHON = sys.executable


def _active_workflow_stage() -> str:
    return manifest_utils.workflow_stage(manifest_utils.load_manifest(ROOT))


class TestSymbolsSSOT(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.path = ROOT / "schema" / "symbols_ssot.json"
        cls.data = sync_ssot_artifacts.load_json(cls.path)
        cls.by_id = {s["id"]: s for s in cls.data["symbols"]}

    def test_count_and_validation(self) -> None:
        self.assertGreaterEqual(len(self.data["symbols"]), 113)
        errors = sync_ssot_artifacts.validate_symbols_ssot(self.data)
        self.assertEqual(errors, [], f"symbols_ssot validation errors: {errors}")

    def test_red_team_three_pathology_locks(self) -> None:
        # 1. Unified forward flow time vs reverse flow time
        self.assertIn("tau_flow", self.by_id)
        self.assertIn("tau_rev", self.by_id)
        self.assertEqual(self.by_id["tau_flow"]["latex"], r"\tau")
        self.assertEqual(self.by_id["tau_rev"]["latex"], r"\tau_{\mathrm{rev}}")
        self.assertTrue(self.by_id["tau_rev"]["forbidden_bare"])

        # 2. Same-chapter collisions: Ch13/17 sigma, Ch10 dual M, Ch14 triple S & matrix Q
        for sid in (
            "sigma_r_std",
            "sigmoid_fn",
            "sigma_inj",
            "m_hops",
            "m_vol",
            "s_step",
            "s_spec",
            "s_sm_part",
            "q_attn",
            "q_int_tensor",
            "q_rot_matrix",
        ):
            self.assertIn(sid, self.by_id, f"Missing red-team disambiguation symbol {sid}")

        # 3. Legacy alias consolidation & bare-temperature prohibition
        self.assertEqual(self.by_id["n_h"]["latex"], "n_h")
        self.assertEqual(self.by_id["n_kv"]["latex"], r"n_{\mathrm{kv}}")
        self.assertEqual(self.by_id["vram_kv"]["latex"], r"\mathrm{VRAM}_{\mathrm{KV}}")
        self.assertTrue(self.by_id["t_temp"]["forbidden_bare"])
        self.assertTrue(self.by_id["w_cfg"]["forbidden_bare"])

        # Preserves conventional cross-chapter reuse list
        ruling = self.data.get("red_team_ruling", {})
        allowed = ruling.get("allowed_cross_chapter_reuse", [])
        self.assertGreaterEqual(len(allowed), 3)


class TestGlossarySSOT(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.path = ROOT / "schema" / "glossary_ssot.json"
        cls.data = sync_ssot_artifacts.load_json(cls.path)

    def test_all_151_terms_preserved_and_enriched(self) -> None:
        terms = self.data["terms"]
        self.assertGreaterEqual(len(terms), 151)
        expected_ids = [f"{i:03d}" for i in range(1, len(terms) + 1)]
        actual_ids = [str(t["id"]) for t in terms]
        self.assertEqual(
            actual_ids,
            expected_ids,
            "glossary_ssot term IDs must form a contiguous 001..N sequence",
        )
        errors = sync_ssot_artifacts.validate_glossary_ssot(
            self.data, root=ROOT, stage=_active_workflow_stage()
        )
        self.assertEqual(errors, [], f"glossary_ssot validation errors: {errors}")

    def test_avoid_en_contains_required_chinglish_phrases(self) -> None:
        all_avoid = set(self.data.get("avoid_en_global", []))
        for term in self.data["terms"]:
            all_avoid.update(term.get("avoid_en", []))
        for phrase in ("Six Gauntlet Gates", "curved marginal road", "sole primary home"):
            self.assertIn(phrase, all_avoid)


class TestBeginnerQA(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.path = ROOT / "docs" / "beginner_qa.json"
        cls.data = sync_ssot_artifacts.load_json(cls.path)

    def test_count_anchors_and_stages(self) -> None:
        self.assertGreaterEqual(len(self.data["items"]), 96)
        errors = sync_ssot_artifacts.validate_beginner_qa(
            self.data, root=ROOT, stage=_active_workflow_stage()
        )
        self.assertEqual(errors, [], f"beginner_qa validation errors: {errors}")

    def test_mandatory_12_beginner_questions_covered(self) -> None:
        corpus = "\n".join(
            item["q_zh"] + " " + " ".join(item["aliases_zh"])
            for item in self.data["items"]
        )
        required_cues = [
            "反讽",
            "blank",
            "INT4",
            "电流声",
            "四声",
            "低延迟语音 Agent",
            "附和",
            "6000",
            "H100",
            "语音税",
            "DPO",
            "GRPO",
            "MIT",
        ]
        for cue in required_cues:
            self.assertIn(cue, corpus, f"Missing required beginner Q&A topic cue: {cue}")


class TestArchitecturesSSOT(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.path = ROOT / "schema" / "architectures_ssot.json"
        cls.data = sync_ssot_artifacts.load_json(cls.path)

    def test_architectures_ssot_validates_cleanly(self) -> None:
        self.assertGreaterEqual(len(self.data.get("exhibits", [])), 1)
        self.assertGreaterEqual(len(self.data.get("categories", [])), 1)
        errors = sync_ssot_artifacts.validate_architectures_ssot(
            root=ROOT, stage=_active_workflow_stage()
        )
        self.assertEqual(errors, [], f"architectures_ssot validation errors: {errors}")


class TestProseLintEn(unittest.TestCase):
    def test_clean_english_passes_strict(self) -> None:
        clean_md = (
            "# Chapter 1 · Clean Sample\n\n"
            "🌐 [简体中文](../chapters/01_problem-definition.md) ｜ **English**\n\n"
            "Real-time voice models bridge raw waveforms and language reasoning—without "
            "“walkie-talkie” pauses. For example, Fig. 1 compares streaming rates at $12.5\\ \\mathrm{Hz}$.\n\n"
            "```python\n"
            "# Machine epsilon inside a fenced code block must be ignored\n"
            "residual = 1.11e-16\n"
            "```\n"
        )
        rep = prose_lint_en.lint_english_text(clean_md, "clean_sample.md")
        self.assertEqual(rep.error_count, 0, f"Unexpected errors: {rep.findings}")
        self.assertEqual(rep.warning_count, 0)

    def test_catches_all_error_and_budget_rules(self) -> None:
        long_sent = " ".join(["word"] * 64) + "."
        dirty_md = (
            "# Dirty Sample\n\n"
            "This line leaks 汉字 inside English prose.\n\n"
            "Use step ① before step ②.\n\n"
            "Avoid Chinese comma，right here.\n\n"
            "Try a 30-Second Hand Calculation, Three Questions to Read Fig. 2, and Three Questions to Read Figure 98.\n\n"
            "Never write sole primary home, Six Gauntlet Gates, or curved marginal road.\n\n"
            "The residual in prose is 2.22e-16 and also $1.0 \\times 10^{-15}$.\n\n"
            f"{long_sent}\n\n"
            "> Callout one.\n\n"
            "> Callout two.\n\n"
            "| Symbol | Role | Meaning | Units |\n"
            "|---|---|---|---|\n"
            "| $x$ | Input | Waveform | scalar |\n"
        )
        rep = prose_lint_en.lint_english_text(
            dirty_md,
            "dirty_sample.md",
            max_callouts=1,
            max_four_col_symbol_tables=0,
        )
        counts = rep.counts_by_rule()
        self.assertEqual(counts.get("cjk_leak"), 1)
        self.assertEqual(counts.get("circled_num"), 1)
        self.assertEqual(counts.get("fullwidth_punct"), 1)
        self.assertEqual(counts.get("mechanical_boilerplate"), 6)
        self.assertEqual(counts.get("machine_zero"), 2)
        self.assertEqual(counts.get("long_sentence"), 1)
        self.assertEqual(counts.get("callout_density"), 1)
        self.assertEqual(counts.get("four_col_symbol_table"), 1)
        self.assertEqual(rep.callout_count, 2)
        self.assertEqual(rep.four_col_symbol_table_count, 1)

    def test_cli_strict_and_json_modes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            clean_p = Path(td) / "clean.md"
            dirty_p = Path(td) / "dirty.md"
            clean_p.write_text("# Title\n\nShort clean sentence.\n", encoding="utf-8")
            dirty_p.write_text("# Title\n\nSee Six Gauntlet Gates ①.\n", encoding="utf-8")

            r_clean = subprocess.run(
                [PYTHON, str(ROOT / "scripts" / "prose_lint_en.py"), "--files", str(clean_p), "--strict", "--json"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            self.assertEqual(r_clean.returncode, 0, r_clean.stderr)
            payload_clean = json.loads(r_clean.stdout)
            self.assertEqual(payload_clean["summary"]["total_errors"], 0)

            r_dirty = subprocess.run(
                [PYTHON, str(ROOT / "scripts" / "prose_lint_en.py"), "--files", str(dirty_p), "--strict", "--json"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            self.assertEqual(r_dirty.returncode, 1)
            payload_dirty = json.loads(r_dirty.stdout)
            self.assertGreaterEqual(payload_dirty["summary"]["total_errors"], 2)

    def test_strict_fragments_default_on_and_opt_out(self) -> None:
        frag_md = (
            "# Fragment Sample\n\n"
            "The loss balances two terms.\n\n"
            "Where $x$ denotes the acoustic frame.\n"
        )
        # Default strict_fragments=True flags standalone 'Where ...' fragments as hard errors
        rep_default = prose_lint_en.lint_english_text(frag_md, "frag_sample.md")
        self.assertEqual(rep_default.where_fragment_count, 1)
        self.assertEqual(rep_default.counts_by_rule().get("where_fragment"), 1)
        self.assertGreaterEqual(rep_default.error_count, 1)

        # Opting out downgrades fragment findings without hiding where_fragment_count
        rep_opt_out = prose_lint_en.lint_english_text(
            frag_md, "frag_sample.md", strict_fragments=False
        )
        self.assertEqual(rep_opt_out.where_fragment_count, 1)
        self.assertEqual(rep_opt_out.counts_by_rule().get("where_fragment", 0), 0)
        self.assertEqual(rep_opt_out.error_count, 0)

        with tempfile.TemporaryDirectory() as td:
            frag_p = Path(td) / "frag.md"
            frag_p.write_text(frag_md, encoding="utf-8")

            r_default = subprocess.run(
                [PYTHON, str(ROOT / "scripts" / "prose_lint_en.py"), "--files", str(frag_p)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            self.assertEqual(r_default.returncode, 1)

            r_compat = subprocess.run(
                [
                    PYTHON,
                    str(ROOT / "scripts" / "prose_lint_en.py"),
                    "--files",
                    str(frag_p),
                    "--strict-fragments",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            self.assertEqual(r_compat.returncode, 1)

            r_disabled = subprocess.run(
                [
                    PYTHON,
                    str(ROOT / "scripts" / "prose_lint_en.py"),
                    "--files",
                    str(frag_p),
                    "--no-strict-fragments",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            self.assertEqual(r_disabled.returncode, 0, r_disabled.stderr)

    def test_cli_baseline_on_real_chapters_en(self) -> None:
        stage = _active_workflow_stage()
        if stage == "zh_rewrite":
            self.skipTest(
                "workflow_stage=zh_rewrite: deferring strict chapters_en baseline until bilingual_release"
            )
        en_files = sorted((ROOT / "chapters_en").glob("*.md"))
        self.assertGreaterEqual(len(en_files), 26)
        proc = subprocess.run(
            [
                PYTHON,
                str(ROOT / "scripts" / "prose_lint_en.py"),
                "--files",
                str(ROOT / "chapters_en"),
                "--strict",
                "--json",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)
        data = json.loads(proc.stdout)
        self.assertEqual(data["summary"]["files_checked"], len(en_files))
        self.assertGreater(data["summary"]["total_words"], 100000)
        self.assertEqual(data["summary"]["total_errors"], 0, data["summary"])
        self.assertEqual(data["summary"]["total_warnings"], 0, data["summary"])


class TestSyncSSOTArtifacts(unittest.TestCase):
    def test_valid_labs_and_toys_baselines(self) -> None:
        labs, sims, micro_toys, tools, _retired = sync_ssot_artifacts.derive_valid_tool_sets(ROOT)
        self.assertGreaterEqual(len(labs), 6)
        self.assertGreaterEqual(len(sims), 8)
        self.assertGreaterEqual(len(micro_toys), 14)
        self.assertEqual(tools, labs | sims)
        self.assertGreaterEqual(len(tools), 14)
        self.assertEqual(sync_ssot_artifacts.VALID_LABS, labs)
        self.assertEqual(sync_ssot_artifacts.VALID_TOYS, sims)
        self.assertEqual(sync_ssot_artifacts.VALID_TOOLS, tools)

    def test_workflow_stage_gating_zh_rewrite_vs_bilingual_release(self) -> None:
        qa_data = copy.deepcopy(sync_ssot_artifacts.load_json(ROOT / "docs" / "beginner_qa.json"))
        qa_data["items"][0]["target_href_en"] = "99_untranslated_v3_chapter.html#sec-99-1"

        errs_zh_rewrite = sync_ssot_artifacts.validate_beginner_qa(
            qa_data, root=ROOT, stage="zh_rewrite"
        )
        self.assertEqual(
            errs_zh_rewrite,
            [],
            f"zh_rewrite stage should gracefully permit untranslated EN target_href_en: {errs_zh_rewrite}",
        )

        errs_bilingual = sync_ssot_artifacts.validate_beginner_qa(
            qa_data, root=ROOT, stage="bilingual_release"
        )
        self.assertTrue(
            any("target_href_en" in e for e in errs_bilingual),
            f"bilingual_release stage must strictly reject unknown EN target_href_en, got: {errs_bilingual}",
        )

    def test_check_cli_passes(self) -> None:
        proc = subprocess.run(
            [PYTHON, str(ROOT / "scripts" / "sync_ssot_artifacts.py"), "--check"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        self.assertIn("OK", proc.stdout)

    def test_render_and_export_bundle(self) -> None:
        errors, datasets = sync_ssot_artifacts.validate_all_ssot(ROOT)
        self.assertEqual(errors, [])
        self.assertIn("architectures", datasets)
        self.assertGreaterEqual(len(datasets["architectures"].get("exhibits", [])), 1)

        md_zh = sync_ssot_artifacts.render_symbols_markdown(datasets["symbols"], lang="zh")
        md_en = sync_ssot_artifacts.render_symbols_markdown(datasets["symbols"], lang="en")
        self.assertIn(r"\tau_{\mathrm{rev}}", md_zh)
        self.assertIn(r"\mathrm{VRAM}_{\mathrm{KV}}", md_en)

        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            written = sync_ssot_artifacts.export_site_artifacts(datasets, out_dir)
            for p in written.values():
                self.assertTrue(p.is_file(), f"Missing exported file {p}")
            js_text = written["js_bundle"].read_text(encoding="utf-8")
            self.assertIn("window.OMNI_V2_SSOT_DATA =", js_text)
            self.assertNotIn("</script>", js_text)
            json_part = js_text.split("window.OMNI_V2_SSOT_DATA = ", 1)[1].rstrip().rstrip(";")
            parsed = json.loads(json_part)
            self.assertEqual(parsed["counts"]["symbols"], len(datasets["symbols"]["symbols"]))
            self.assertGreaterEqual(parsed["counts"]["symbols"], 113)
            self.assertEqual(parsed["counts"]["glossary_terms"], len(datasets["glossary"]["terms"]))
            self.assertGreaterEqual(parsed["counts"]["glossary_terms"], 151)
            self.assertEqual(parsed["counts"]["beginner_qa"], len(datasets["beginner_qa"]["items"]))
            self.assertGreaterEqual(parsed["counts"]["beginner_qa"], 96)
            self.assertEqual(len(parsed["bundle_sha256"]), 64)


if __name__ == "__main__":
    unittest.main()
