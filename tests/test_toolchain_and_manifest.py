"""Toolchain contract tests: style_lint denylist, bloat cap, manifest, and lockfile."""
from __future__ import annotations

from fnmatch import fnmatchcase
import copy
import json
from pathlib import Path
import tempfile
import tomllib
import unittest

from scripts.audit_fact_preservation import (
    audit_denylisted_arxiv,
    audit_edition_cutoff_date,
    diff_formula_blocks,
    diff_numeric_unit_facts,
    run_audit,
)
from scripts.manifest_utils import (
    active_architecture,
    active_equation_prefix_regex,
    active_volume_keys,
    all_appendix_entries,
    authored_chapters,
    authored_exercise_docs,
    authored_labs,
    authored_micro_simulators,
    authored_research,
    edition_cutoff_date,
    is_v3_active,
    is_v4_active,
    load_manifest,
    pdf_delivery_mode,
    pdf_manifest_digest_bytes,
    pdf_volumes,
    quality_floors,
    retired_lab_redirects,
    v2_architecture,
    v3_architecture,
    v3_equation_prefix_regex,
    v4_architecture,
    v4_equation_prefix_regex,
    valid_figure_host_dirs,
    validate_chapter_code_pkg,
    volume_pdf_gates,
    workflow_stage,
)
from scripts.portable_figure_report_checks import _manifest_edition_cutoff_date, _oracle_fig67
from scripts.run_portable_ci import (
    PHASE_BC_RELEASE_ONLY_TESTS,
    discover_evergreen_test_modules,
    resolve_ci_profile,
    should_run_legacy_phase2_conservation,
)
from scripts.style_lint import lint_text
from scripts.sync_glossary import render_english_section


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
        m = load_manifest()
        hard_kb = int(m.get("chapter_hard_kb", 250))
        self.assertGreater(hard_kb, 0)
        para = ("a" * 200) + "\n\n"
        repeat_count = ((hard_kb + 5) * 1024) // len(para) + 1
        oversized = "# Big\n\n" + (para * repeat_count)
        self.assertGreater(len(oversized.encode("utf-8")), hard_kb * 1024)
        rep = lint_text(oversized, "big.md", manifest=m)
        self.assertIn("chapter_bloat_cap", {f.rule for f in rep.hard_fails})

        within_cap = "# Normal\n\n" + (para * 10)
        rep_ok = lint_text(within_cap, "normal.md", manifest=m)
        self.assertNotIn("chapter_bloat_cap", {f.rule for f in rep_ok.hard_fails})

    def test_tex_chinese_punctuation_blocked(self):
        sample = "# Math\n\n测试公式 $x + y，z = 1$。\n"
        rep = lint_text(sample, "math.md")
        self.assertIn("tex_cjk_punct", {f.rule for f in rep.hard_fails})

    def test_manifest_has_26_chapters_and_8_handbooks(self):
        """Manifest & disk counts satisfy dynamic quality floors across v2.1, v3.0, and v4.0."""
        repo_root = Path(__file__).resolve().parents[1]
        m = load_manifest()
        floors = quality_floors(m)
        chapters = authored_chapters(m)
        self.assertEqual(len(chapters), len(m["chapters"]))
        self.assertGreaterEqual(len(chapters), floors["min_chapters"])
        self.assertGreaterEqual(len(chapters), 26)
        zh_files = list((repo_root / "chapters").glob("*.md"))
        en_files = list((repo_root / "chapters_en").glob("*.md"))
        if workflow_stage(m) == "zh_rewrite":
            # In zh_rewrite stage, ZH chapters lead (v4: 70 chapters) while EN stays at v3 44-chapter baseline until bilingual sync
            self.assertGreaterEqual(len(zh_files), len(chapters))
            for ch in chapters:
                self.assertTrue((repo_root / "chapters" / ch["file"]).is_file(), ch["file"])
            if is_v4_active(m):
                self.assertGreaterEqual(len(en_files), 44)
            else:
                self.assertGreaterEqual(len(en_files), len(chapters))
                for ch in chapters:
                    self.assertTrue((repo_root / "chapters_en" / ch["file"]).is_file(), ch["file"])
        else:
            self.assertEqual(len(zh_files), len(chapters))
            self.assertEqual(len(en_files), len(chapters))
            for ch in chapters:
                self.assertTrue((repo_root / "chapters" / ch["file"]).is_file(), ch["file"])
                self.assertTrue((repo_root / "chapters_en" / ch["file"]).is_file(), ch["file"])
        for ch in chapters:
            pkg = validate_chapter_code_pkg(ch, root=repo_root)
            if ch["id"] == "overview":
                self.assertIsNone(pkg)
            elif not is_v3_active(m) and not is_v4_active(m):
                self.assertIsNotNone(pkg)
        handbooks = authored_research(m)
        self.assertEqual(len(handbooks), len(m["research_handbooks"]))
        self.assertGreaterEqual(len(handbooks), floors["min_research_handbooks"])
        labs = authored_labs(m)
        sims = authored_micro_simulators(m)
        self.assertEqual(len(labs), len(m["browser_labs"]))
        if is_v4_active(m):
            retired = retired_lab_redirects(m)
            retired_sims = [
                Path(s["file"]).name
                for s in m.get("micro_simulators", [])
                if not s.get("authored", True)
            ]
            self.assertEqual(len(chapters), 70)
            self.assertEqual(len(handbooks), 8)
            ex_docs = authored_exercise_docs(m)
            self.assertGreaterEqual(len(ex_docs), 39)
            self.assertIn("capstones.md", {e["file"] for e in ex_docs})
            self.assertEqual(len(labs), 6)
            self.assertEqual(len(sims), 8)
            self.assertEqual(len(labs) + len(sims), 14)
            self.assertEqual(len(retired), 4)
            self.assertEqual(set(retired_sims), set(retired.keys()))
            self.assertEqual(len(sims) + len(retired), len(m.get("micro_simulators", [])))
        elif is_v3_active(m):
            retired = retired_lab_redirects(m)
            retired_sims = [
                Path(s["file"]).name
                for s in m.get("micro_simulators", [])
                if not s.get("authored", True)
            ]
            self.assertEqual(len(chapters), 44)
            self.assertEqual(len(handbooks), 8)
            ex_docs = authored_exercise_docs(m)
            self.assertEqual(len(ex_docs), 39)
            self.assertEqual(sum(1 for e in ex_docs if str(e["file"]).startswith("ex")), 38)
            self.assertIn("capstones.md", {e["file"] for e in ex_docs})
            self.assertEqual(len(labs), 6)
            self.assertEqual(len(sims), 8)
            self.assertEqual(len(labs) + len(sims), 14)
            self.assertEqual(len(retired), 4)
            self.assertEqual(set(retired_sims), set(retired.keys()))
            self.assertEqual(len(sims) + len(retired), len(m.get("micro_simulators", [])))
        else:
            self.assertEqual(len(sims), len(m.get("micro_simulators", [])))
        self.assertGreaterEqual(len(labs), floors["min_browser_labs"])
        self.assertGreaterEqual(len(sims), floors["min_micro_simulators"])
        self.assertGreaterEqual(
            len(labs) + len(sims),
            floors["min_browser_labs"] + floors["min_micro_simulators"],
        )
        toys_on_disk = list((repo_root / "codes" / "toys").glob("toy*.py"))
        self.assertGreaterEqual(len(toys_on_disk), floors["min_micro_toys"])
        self.assertGreaterEqual(len(toys_on_disk), 18 if (is_v3_active(m) or is_v4_active(m)) else 14)

        # Verify scripts/omni_lab.py exposes the 8 v3 top-level subcommands cleanly
        from scripts import omni_lab

        parser = omni_lab.build_parser()
        sub_actions = [a for a in parser._actions if getattr(a, "choices", None)]
        self.assertTrue(sub_actions)
        self.assertEqual(
            set(sub_actions[0].choices.keys()),
            {"list", "labs", "run", "audio", "doctor", "toy", "check", "workshop"},
        )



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

    def test_edition_cutoff_date_workflow_stage_and_slimmed_quality_floors(self):
        from scripts import quality_check, quality_check_en

        m = load_manifest()
        self.assertEqual(edition_cutoff_date(m), "2026-12-25")
        self.assertIn(workflow_stage(m), {"zh_rewrite", "bilingual_release"})

        # Fallbacks on empty manifest dict & validation on malformed values
        self.assertEqual(edition_cutoff_date({}), "2026-12-25")
        self.assertEqual(workflow_stage({}), "zh_rewrite")
        with self.assertRaises(ValueError):
            edition_cutoff_date({"edition_cutoff_date": "2026/12/25"})
        with self.assertRaises(ValueError):
            workflow_stage({"workflow_stage": "unknown_stage"})

        # Active architecture schema: dynamically derived via manifest_utils (v2 3-vol or v3 9-vol)
        arch = active_architecture(m)
        self.assertIsInstance(arch, dict)
        vol_keys = active_volume_keys(m)
        self.assertGreaterEqual(len(vol_keys), 3)
        vols = arch.get("pdf_volumes", {})
        self.assertIsInstance(vols, dict)
        self.assertEqual(list(vols.keys()), vol_keys)
        for vol_key in vol_keys:
            self.assertIsInstance(vols[vol_key].get("chapters"), list)
            gates = volume_pdf_gates(m, vol_key)
            self.assertGreater(gates["min_pages"], 0)
            self.assertGreater(gates["min_formulas"], 0)
            self.assertGreater(gates["max_bytes"], 0)
            self.assertGreaterEqual(gates["min_ctm"], 0.70)
        all_vol_chapters = [cid for vol in vols.values() for cid in vol.get("chapters", [])]
        self.assertEqual(len(all_vol_chapters), len(set(all_vol_chapters)))
        self.assertEqual(set(all_vol_chapters), {ch["id"] for ch in authored_chapters(m)})
        self.assertIsInstance(authored_exercise_docs(m), list)

        # Active pdf_volumes matches active_volume_keys (v4 12-vol, v3 9-vol, or v2 3-vol), while legacy v2_architecture stays intact
        active_vols = pdf_volumes(m)
        self.assertEqual(list(active_vols.keys()), vol_keys)
        if is_v4_active(m):
            self.assertEqual(len(vol_keys), 12)
            self.assertEqual(pdf_delivery_mode(m), "release-manifest")
        elif is_v3_active(m):
            self.assertEqual(len(vol_keys), 9)
            self.assertEqual(pdf_delivery_mode(m), "release-manifest")

        v2_arch = v2_architecture(m)
        self.assertIsInstance(v2_arch, dict)
        v2_vols = v2_arch.get("pdf_volumes", {})
        self.assertEqual(
            list(v2_vols.keys()),
            ["vol1_core", "vol2_frontiers_handbooks", "vol3_workbook_reference"],
        )
        self.assertIsInstance(v2_arch.get("exercise_books"), list)

        # Quality floors stay within reasonable bounds & dynamically drive quality_check{,_en}
        raw_floors = m["quality_floors"]
        self.assertIn(
            raw_floors["enforcement_profile"],
            {
                "v2-zh-dev",
                "zh-dev",
                "full-release",
                "v2-release",
                "v3-zh-dev",
                "v3-release",
                "v4-zh-rewrite",
                "v4-release",
            },
        )
        self.assertGreaterEqual(raw_floors["min_equations"], 100)
        self.assertLessEqual(raw_floors["min_equations"], 2000)
        self.assertGreaterEqual(raw_floors["pdf_min_pages"], 30)
        self.assertLessEqual(raw_floors["pdf_min_pages"], 2500)
        self.assertGreaterEqual(raw_floors["pdf_min_formulas"], 80)
        self.assertLessEqual(raw_floors["pdf_min_formulas"], 25000)

        floors = quality_floors(m)
        for required_key in (
            "min_chapters",
            "min_research_handbooks",
            "min_browser_labs",
            "min_micro_simulators",
            "min_micro_toys",
            "min_figures",
            "min_quant_reports",
            "min_exercises",
            "min_equations",
            "pdf_min_pages",
            "pdf_min_formulas",
            "min_audio_wavs",
            "min_bundled_audio_wavs",
            "min_site_audio_players",
            "min_language_bar_docs",
            "min_lockfile_pinned",
        ):
            self.assertIn(required_key, floors)
            self.assertIsInstance(floors[required_key], int)

        self.assertGreaterEqual(floors["min_browser_labs"], 6)
        self.assertGreaterEqual(floors["min_micro_simulators"], 8)
        self.assertGreaterEqual(len(authored_labs(m)), floors["min_browser_labs"])
        self.assertGreaterEqual(len(authored_micro_simulators(m)), floors["min_micro_simulators"])

        self.assertEqual(quality_check.EXPECTED_SITE_MIN_EQ_ANCHORS, floors["min_equations"])
        self.assertEqual(quality_check_en.EXPECTED_SITE_MIN_EQ_ANCHORS, floors["min_equations"])
        self.assertEqual(quality_check.EXPECTED_PDF_MIN_PAGES, floors["pdf_min_pages"])
        self.assertEqual(quality_check_en.EXPECTED_PDF_MIN_PAGES, floors["pdf_min_pages"])
        self.assertEqual(quality_check.EXPECTED_PDF_MIN_FORMULAS, floors["pdf_min_formulas"])
        self.assertEqual(quality_check_en.EXPECTED_PDF_MIN_FORMULAS, floors["pdf_min_formulas"])

    def test_v3_architecture_and_manifest_utils_contracts(self):
        """Validate v3_architecture (9-vol pdf_volumes, pdf_gates, retired_lab_redirects) and manifest_utils helpers."""
        repo_root = Path(__file__).resolve().parents[1]
        m = load_manifest()

        v3 = v3_architecture(m)
        self.assertIsInstance(v3, dict)
        self.assertEqual(v3.get("edition"), "3.0")
        self.assertIsInstance(is_v3_active(m), bool)

        # 9-volume v3 pdf_volumes contract & per-volume pdf_gates
        v3_vols = v3.get("pdf_volumes")
        self.assertIsInstance(v3_vols, dict)
        expected_v3_vol_keys = [
            "vol0_beginner_ramp",
            "vol1_perception_asr",
            "vol2_thinker_brain",
            "vol3_duplex_agent_serving",
            "vol4_training_rl_safety",
            "vol5_datasets_benchmarks",
            "vol6_electives_gen_spatial",
            "vol7_workbook_appendices",
            "vol8_handbooks_workshops",
        ]
        self.assertEqual(list(v3_vols.keys()), expected_v3_vol_keys)

        all_v3_chapters: list[str] = []
        all_v3_handbooks: list[str] = []
        for idx, vol_key in enumerate(expected_v3_vol_keys):
            spec = v3_vols[vol_key]
            self.assertEqual(spec.get("volume_code"), f"Vol.{idx}")
            self.assertEqual(spec.get("slug"), f"vol{idx}")
            self.assertTrue(spec.get("title_zh"))
            self.assertTrue(spec.get("title_en"))
            self.assertIsInstance(spec.get("chapters"), list)
            self.assertIsInstance(spec.get("research_handbooks"), list)
            all_v3_chapters.extend(spec["chapters"])
            all_v3_handbooks.extend(spec["research_handbooks"])

            gates = volume_pdf_gates(m, vol_key)
            for gate_key in (
                "min_pages",
                "max_pages",
                "min_formulas",
                "min_lbody",
                "min_bookmarks",
                "max_bytes",
                "min_ctm",
            ):
                self.assertIn(gate_key, gates, f"{vol_key} missing pdf_gates.{gate_key}")
            self.assertGreater(gates["min_pages"], 0)
            self.assertLessEqual(gates["min_pages"], gates["max_pages"])
            self.assertGreater(gates["min_formulas"], 0)
            self.assertGreater(gates["min_lbody"], 0)
            self.assertGreater(gates["min_bookmarks"], 0)
            self.assertGreater(gates["max_bytes"], 0)
            self.assertLessEqual(gates["max_bytes"], 52428800)
            self.assertGreaterEqual(gates["min_ctm"], 0.70)
            self.assertLessEqual(gates["min_ctm"], 1.0)

        self.assertEqual(len(all_v3_chapters), len(set(all_v3_chapters)))
        v3_floors = v3.get("quality_floors_v3", {})
        self.assertIsInstance(v3_floors, dict)
        self.assertGreaterEqual(len(all_v3_chapters), v3_floors.get("min_chapters", 26))
        self.assertEqual(len(all_v3_handbooks), len(set(all_v3_handbooks)))
        self.assertGreaterEqual(len(all_v3_handbooks), v3_floors.get("min_research_handbooks", 8))

        with self.assertRaises(KeyError):
            volume_pdf_gates(m, "vol99_nonexistent")
        with self.assertRaises(KeyError):
            volume_pdf_gates(m, "")

        # Dynamic active_architecture / active_volume_keys switching (synthetic v2 vs v3 vs v4 toggle)
        m_v2 = copy.deepcopy(m)
        m_v2["v3_architecture"]["active"] = False
        if isinstance(m_v2.get("v4_architecture"), dict):
            m_v2["v4_architecture"]["active"] = False
        self.assertFalse(is_v3_active(m_v2))
        self.assertFalse(is_v4_active(m_v2))
        self.assertEqual(active_architecture(m_v2), v2_architecture(m_v2))
        self.assertEqual(
            active_volume_keys(m_v2),
            ["vol1_core", "vol2_frontiers_handbooks", "vol3_workbook_reference"],
        )

        m_v3 = copy.deepcopy(m)
        m_v3["v3_architecture"]["active"] = True
        if isinstance(m_v3.get("v4_architecture"), dict):
            m_v3["v4_architecture"]["active"] = False
        self.assertTrue(is_v3_active(m_v3))
        self.assertFalse(is_v4_active(m_v3))
        self.assertEqual(active_architecture(m_v3), v3_architecture(m_v3))
        self.assertEqual(active_volume_keys(m_v3), expected_v3_vol_keys)

        # v4_architecture (12 volumes / 70 chapters / 143 equation namespaces) contract
        v4 = v4_architecture(m)
        self.assertIsInstance(v4, dict)
        self.assertEqual(v4.get("edition"), "4.0")
        self.assertEqual(v4.get("equation_namespace_count"), 143)
        expected_v4_vol_keys = [
            "vol00_beginner_ramp",
            "vol01_acoustics_codec_ssl",
            "vol02_perception_asr_speaker",
            "vol03_thinker_pretrain_flagships",
            "vol04_rl_interp_safety",
            "vol05_talker_duplex_serving_agent",
            "vol06_corpora_encyclopedia",
            "vol07_benchmarks_eval_encyclopedia",
            "vol08_electives_gen_spatial_science",
            "vol09_workbook_solutions_part1",
            "vol10_workbook_appendices",
            "vol11_engineering_handbooks_workshops",
        ]
        m_v4 = copy.deepcopy(m)
        m_v4["v3_architecture"]["active"] = False
        m_v4["v4_architecture"]["active"] = True
        self.assertTrue(is_v4_active(m_v4))
        self.assertEqual(active_volume_keys(m_v4), expected_v4_vol_keys)
        v4_vols = pdf_volumes(m_v4)
        self.assertEqual(list(v4_vols.keys()), expected_v4_vol_keys)
        all_v4_chapters: list[str] = []
        all_v4_handbooks: list[str] = []
        for idx, vol_key in enumerate(expected_v4_vol_keys):
            spec = v4_vols[vol_key]
            self.assertEqual(spec.get("volume_code"), f"Vol.{idx}")
            self.assertEqual(spec.get("slug"), f"vol{idx}")
            self.assertTrue(spec.get("title_zh"))
            self.assertTrue(spec.get("title_en"))
            all_v4_chapters.extend(spec.get("chapters", []))
            all_v4_handbooks.extend(spec.get("research_handbooks", []))
            gates = volume_pdf_gates(m_v4, vol_key)
            for gate_key in (
                "min_pages",
                "max_pages",
                "min_formulas",
                "min_lbody",
                "min_bookmarks",
                "max_bytes",
                "min_ctm",
            ):
                self.assertIn(gate_key, gates, f"{vol_key} missing pdf_gates.{gate_key}")
            self.assertGreater(gates["min_pages"], 0)
            self.assertLessEqual(gates["min_pages"], gates["max_pages"])
            self.assertGreater(gates["max_bytes"], 0)
            self.assertLessEqual(gates["max_bytes"], 52428800)
            self.assertGreaterEqual(gates["min_ctm"], 0.70)
            self.assertLessEqual(gates["min_ctm"], 1.0)
        self.assertEqual(len(all_v4_chapters), 70)
        self.assertEqual(len(all_v4_chapters), len(set(all_v4_chapters)))
        self.assertEqual(len(all_v4_handbooks), 8)
        self.assertEqual(len(all_v4_handbooks), len(set(all_v4_handbooks)))

        # pdf_delivery_mode validation & fallbacks
        self.assertIn(pdf_delivery_mode(m), {"local", "release-manifest"})
        self.assertEqual(pdf_delivery_mode({}), "local")
        self.assertEqual(pdf_delivery_mode({"pdf_delivery_mode": "release-manifest"}), "release-manifest")
        with self.assertRaises(ValueError):
            pdf_delivery_mode({"pdf_delivery_mode": "invalid_mode"})

        # retired_lab_redirects schema, deep-copy isolation & existing target files
        redirects = retired_lab_redirects(m)
        expected_retired = {
            "sim02_frontend_mel_rf.html",
            "sim14_masked_diffusion_lm.html",
            "sim18_duplex_timeline_microscope.html",
            "sim19_serving_rl_step_sandbox.html",
        }
        self.assertEqual(set(redirects.keys()), expected_retired)
        for html_name, spec in redirects.items():
            self.assertTrue(spec.get("id"), html_name)
            self.assertTrue(spec.get("source"), html_name)
            self.assertTrue(spec.get("default_target"), html_name)
            target_path = spec.get("default_target_path")
            self.assertTrue(target_path and (repo_root / target_path).is_file(), (html_name, target_path))
            self.assertTrue(spec.get("default_tab"), html_name)
            self.assertIsInstance(spec.get("tab_routes"), dict)
            self.assertIsInstance(spec.get("preserve_params"), list)
        self.assertEqual(
            redirects["sim19_serving_rl_step_sandbox.html"]["tab_routes"].get("grpo"),
            "lab05_grpo_diffro_alignment.html?tab=grpo",
        )
        # Mutating returned dict must not mutate cached/source manifest
        redirects["sim02_frontend_mel_rf.html"]["default_tab"] = "mutated"
        self.assertNotEqual(
            retired_lab_redirects(m)["sim02_frontend_mel_rf.html"]["default_tab"],
            "mutated",
        )

        # all_appendix_entries, valid_figure_host_dirs, v3_equation_prefix_regex
        appendix_ids = {entry["id"] for entry in all_appendix_entries(m)}
        self.assertTrue({"appendix_a", "appendix_b", "appendix_c"}.issubset(appendix_ids))

        host_dirs = valid_figure_host_dirs(m)
        for required_dir in ("chapters/", "exercises/", "docs/extensions/", "ecosystem/"):
            self.assertIn(required_dir, host_dirs)

        eq_re = v3_equation_prefix_regex()
        valid_prefixes = (
            ["0", "0a", "0b", "0c"]
            + [str(i) for i in range(1, 38)]
            + ["A", "B", "C"]
            + [f"S{i}" for i in range(1, 39)]
            + [f"H{i}" for i in range(0, 8)]
        )
        self.assertEqual(len(valid_prefixes), 90)
        for prefix in valid_prefixes:
            self.assertIsNotNone(eq_re.fullmatch(prefix), f"Expected valid v3 prefix: {prefix!r}")
        for bad_prefix in ("", "0d", "38", "D", "S0", "S39", "H8", "ch01"):
            self.assertIsNone(eq_re.fullmatch(bad_prefix), f"Expected invalid v3 prefix: {bad_prefix!r}")

        eq4_re = v4_equation_prefix_regex()
        valid_v4_prefixes = (
            ["0", "0a", "0b", "0c"]
            + [str(i) for i in range(1, 64)]
            + ["A", "B", "C", "CAP"]
            + [f"S{i}" for i in range(0, 64)]
            + [f"H{i}" for i in range(0, 8)]
        )
        self.assertEqual(len(valid_v4_prefixes), 143)
        for prefix in valid_v4_prefixes:
            self.assertIsNotNone(eq4_re.fullmatch(prefix), f"Expected valid v4 prefix: {prefix!r}")
        for bad_prefix in ("", "0d", "64", "D", "S64", "H8", "ch01", "CAP1"):
            self.assertIsNone(eq4_re.fullmatch(bad_prefix), f"Expected invalid v4 prefix: {bad_prefix!r}")
        self.assertIs(active_equation_prefix_regex(m_v4), eq4_re)
        self.assertIs(active_equation_prefix_regex(m_v3), eq_re)

        # pdf_manifest_digest_bytes strips inactive v3_architecture/v4_architecture for v2.1.0 digest parity
        m_v2_stripped = copy.deepcopy(m_v2)
        m_v2_stripped.pop("v4_architecture", None)
        m_v2_stripped.pop("v3_architecture", None)
        m_v2_stripped.pop("pdf_delivery_mode", None)
        m_v2["pdf_delivery_mode"] = "local"
        self.assertEqual(pdf_manifest_digest_bytes(m_v2), pdf_manifest_digest_bytes(m_v2_stripped))
        self.assertNotEqual(pdf_manifest_digest_bytes(m_v3), pdf_manifest_digest_bytes(m_v2_stripped))
        self.assertNotEqual(pdf_manifest_digest_bytes(m_v4), pdf_manifest_digest_bytes(m_v2_stripped))

    def test_sync_glossary_and_fig67_oracle_read_manifest_cutoff_dynamically(self):
        en_sec = render_english_section("21_appendix-symbols-math.md", "21", 26, cutoff_date="2026-12-25")
        self.assertIn("(cutoff `2026-12-25`)", en_sec)
        self.assertNotIn("(cutoff `2026-12-15`)", en_sec)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "scripts").mkdir(parents=True)
            (root / "reports" / "snapshots").mkdir(parents=True)
            (root / "scripts" / "book_manifest.json").write_text(
                json.dumps({"edition_cutoff_date": "2026-12-25"}), encoding="utf-8"
            )
            self.assertEqual(_manifest_edition_cutoff_date(root), "2026-12-25")

            snap = {
                "snapshot_date": "2026-12-25",
                "sota_matrices": {
                    "matrix_1_open_asr_leaderboard": {
                        "entries": [
                            {"model": "Qwen3-ASR-1.7B", "suite": "legacy_8set", "rtfx": None},
                            *[{"model": f"M{i}", "suite": "legacy_8set", "rtfx": 100.0} for i in range(6)],
                        ]
                    },
                    "matrix_2_seed_tts_and_emergent_tts": {"seed_tts_eval": [{}] * 12},
                    "matrix_3_neural_codec_reconstruction": {"signal_and_perceptual_table": [{}] * 12},
                    "matrix_4_audio_understanding_and_reasoning": {"entries": [{}] * 12},
                },
            }
            (root / "reports" / "snapshots" / "2026-12.json").write_text(json.dumps(snap), encoding="utf-8")

            from scripts.portable_figure_report_checks import _ASR_TABLE_3

            metrics = {
                "snapshot_date": "2026-12-25",
                "asr_count": 6,
                "understanding_count": 11,
                "tts_count": 10,
                "codec_count": 11,
                "asr_pairs": _ASR_TABLE_3,
            }
            _oracle_fig67(metrics, root)

            # Drifted snapshot date must fail immediately
            bad_metrics = dict(metrics, snapshot_date="2026-12-15")
            with self.assertRaises(ValueError):
                _oracle_fig67(bad_metrics, root)

    def test_audit_fact_preservation_denylist_cutoff_and_formula_diff_guard(self):
        # 1. Synthetic synced repo passes checks (a) and (b)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "scripts").mkdir(parents=True)
            (root / "reports" / "snapshots").mkdir(parents=True)
            (root / "chapters").mkdir(parents=True)
            (root / "chapters_en").mkdir(parents=True)
            manifest = {
                "edition_cutoff_date": "2026-12-25",
                "workflow_stage": "zh_rewrite",
                "denylisted_arxiv_ids": ["2409.15258", "1906.06735"],
                "chapters": [{"id": "overview", "file": "00_overview.md", "authored": True}],
            }
            (root / "scripts" / "book_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            (root / "reports" / "snapshots" / "2026-12.json").write_text(
                json.dumps({"snapshot_date": "2026-12-25"}), encoding="utf-8"
            )
            (root / "README.md").write_text(
                "[![Cutoff: 2026-12-25](https://img.shields.io/badge/Cutoff-2026--12--25-1F5A92)](x)\n"
                "> **信息截止日期：2026-12-25**。\n",
                encoding="utf-8",
            )
            (root / "README_EN.md").write_text(
                "[![Cutoff: 2026-12-25](https://img.shields.io/badge/Cutoff-2026--12--25-1F5A92)](x)\n"
                "> **Edition cutoff date: 2026-12-25**.\n",
                encoding="utf-8",
            )
            (root / "chapters" / "00_overview.md").write_text(
                "> **信息截止日期：2026-12-25**。\n", encoding="utf-8"
            )
            (root / "chapters_en" / "00_overview.md").write_text(
                "> **Information cutoff: 2026-12-25**.\n", encoding="utf-8"
            )
            (root / "AGENTS.md").write_text(
                "信息截止日期为 **`2026-12-25`**。\n", encoding="utf-8"
            )
            (root / "AGENTS_EN.md").write_text(
                "information cutoff of **`2026-12-25`**.\n", encoding="utf-8"
            )

            res_ok = run_audit(root)
            self.assertTrue(res_ok["passed"], res_ok)
            self.assertTrue(res_ok["denylisted_arxiv"]["passed"])
            self.assertTrue(res_ok["edition_cutoff_date"]["passed"])

            # Drifted README cutoff fails check (b)
            (root / "README.md").write_text("> **信息截止日期：2026-12-15**。\n", encoding="utf-8")
            res_drift = audit_edition_cutoff_date(root, manifest)
            self.assertFalse(res_drift["passed"])
            self.assertEqual(res_drift["mismatch_count"], 1)

            # Leaked denylisted arXiv ID fails check (a), while fenced errata block is ignored
            (root / "chapters" / "00_overview.md").write_text(
                "```json\n{\"denylisted\": \"2409.15258\"}\n```\n正文正常。\n", encoding="utf-8"
            )
            self.assertTrue(audit_denylisted_arxiv(root, manifest)["passed"])
            (root / "chapters" / "00_overview.md").write_text(
                "正文误写 SyncLLM 2409.15258。\n", encoding="utf-8"
            )
            res_leak = audit_denylisted_arxiv(root, manifest)
            self.assertFalse(res_leak["passed"])
            self.assertEqual(res_leak["leak_count"], 1)

        # 2. Numeric + unit preservation diff
        base_txt = "采样率 24 kHz，延迟 1,150 ms 降到 320 ms，信噪比 98.09 dB，定价 $0.05/min。"
        curr_txt = "采样率 24 kHz，延迟 320 ms，定价 $0.05/min。"
        num_diff = diff_numeric_unit_facts(base_txt, curr_txt, "ch00.md")
        self.assertIn("1150 ms", num_diff["removed"])
        self.assertIn("98.09 db", num_diff["removed"])
        self.assertEqual(num_diff["added"], [])

        # 3. Formula Diff Guard catches sign flip, log base swap, bounds loss, and denominator change
        base_eq = (
            "$$\n"
            r"\mathcal{L} = -\sum_{i=1}^{N} \frac{\log_2 p_\theta(y_i)}{\sqrt{d_k}} + \beta \sigma \tag{1-1}"
            "\n$$\n"
        )
        corrupted_eq = (
            "$$\n"
            r"\mathcal{L} = +\sum_{i=0}^{N} \frac{\ln p_\theta(y_i)}{d_k} - \beta \tag{1-1}"
            "\n$$\n"
        )
        fdiff = diff_formula_blocks(base_eq, corrupted_eq, "ch01.md")
        kinds = {a["kind"] for a in fdiff["alerts"]}
        self.assertGreater(fdiff["high_alert_count"], 0)
        self.assertIn("log_base_or_fn_change", kinds)
        self.assertIn("bounds_change", kinds)
        self.assertIn("normalization_factor_change", kinds)
        self.assertIn("symbol_removed", kinds)

        # Unchanged formula produces 0 alerts
        fdiff_ok = diff_formula_blocks(base_eq, base_eq, "ch01.md")
        self.assertEqual(fdiff_ok["alerts"], [])

        # 4. v2_tolerance: <=1% rounding (98.09 dB -> 98.1 dB), e-10..e-18 float residuals,
        #    and <details>-folded / simplified intermediate derivations do not hard-block.
        num_v2 = diff_numeric_unit_facts(
            "信噪比 98.09 dB，浮点残差 1e-16 dB，延迟 320 ms。",
            "信噪比 98.1 dB，延迟 320 ms。",
            "ch00.md",
            v2_tolerance=True,
        )
        self.assertEqual(num_v2["removed"], [])
        self.assertEqual(len(num_v2["rounded_preserved"]), 1)

        base_multi = (
            "$$\n\\begin{aligned}\n"
            r"y &= a + b + c \\" + "\n"
            r"&= a + d \tag{3-1}" + "\n"
            "\\end{aligned}\n$$\n"
        )
        curr_simple = (
            "$$\n"
            r"y = a + d \tag{3-1}"
            "\n$$\n<details><summary>推导</summary>\n$$b + c = d$$\n</details>\n"
        )
        fdiff_v2 = diff_formula_blocks(base_multi, curr_simple, "ch03.md", v2_tolerance=True)
        self.assertEqual(fdiff_v2["high_alert_count"], 0)
        # Genuine single-line sign/log/bounds corruption still triggers high alerts even under v2_tolerance
        fdiff_corrupt_v2 = diff_formula_blocks(base_eq, corrupted_eq, "ch01.md", v2_tolerance=True)
        self.assertGreater(fdiff_corrupt_v2["high_alert_count"], 0)

    def test_v2_equation_tags_and_legacy_redirects_exercise_books(self):
        from scripts.legacy_redirects import load_redirect_spec
        from scripts.quality_check import TAG_RE, validate_chapter_equation_tags

        # 2-tier main + <details> folded derivations allowed for any chapter
        folded_md = (
            "# Ch 03\n\n$$a = b \\tag{3-1}$$\n\n$$c = d \\tag{3-3}$$\n\n"
            "<details><summary>推导</summary>\n$$e = f \\tag{3-2}$$\n</details>\n"
        )
        errs_ok: list[str] = []
        tags_ok = [(m.group(1), int(m.group(2)), m.group(3)) for m in TAG_RE.finditer(folded_md)]
        validate_chapter_equation_tags(folded_md, tags_ok, "chapters/03_demo.md", errs_ok)
        self.assertEqual(errs_ok, [])

        # Mixed prefix, duplicate tag, and orphan sub-tag still hard-fail
        for bad_md, expected_substr in (
            ("$$a=1 \\tag{3-1}$$\n$$b=2 \\tag{4-2}$$\n", "Mixed chapter prefixes"),
            ("$$a=1 \\tag{3-1}$$\n$$b=2 \\tag{3-1}$$\n", "Duplicate equation"),
            ("$$a=1 \\tag{3-2a}$$\n", "Orphan sub-tag"),
        ):
            errs_bad: list[str] = []
            bt = [(m.group(1), int(m.group(2)), m.group(3)) for m in TAG_RE.finditer(bad_md)]
            validate_chapter_equation_tags(bad_md, bt, "chapters/03_demo.md", errs_bad)
            self.assertTrue(any(expected_substr in e for e in errs_bad), (expected_substr, errs_bad))

        # legacy_redirects.load_redirect_spec accepts exercise_books flat HTML targets
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "legacy_redirects.json"
            cfg.write_text(
                json.dumps({
                    "schema_version": 1,
                    "redirects": {
                        "00_old.html": {
                            "default": "00_math-foundations.html",
                            "fragments": {"e00-01": "ex00_math.html#e00-01"},
                        }
                    },
                    "in_page_fragment_redirects": {
                        "00_math-foundations.html": {
                            "e00-01": "ex00_math.html#e00-01"
                        }
                    },
                }),
                encoding="utf-8",
            )
            synth_manifest = {
                "chapters": [{"id": "ch00", "file": "00_math-foundations.md", "html": "00_math-foundations.html", "authored": True}],
                "v2_architecture": {
                    "exercise_books": [
                        {"id": "ex00", "file": "ex00_math.md", "html": "ex00_math.html", "authored": True}
                    ]
                },
            }
            spec = load_redirect_spec(cfg, manifest=synth_manifest)
            self.assertEqual(
                spec["active_redirects"]["00_old.html"]["parsed_fragments"]["e00-01"],
                ("ex00_math.html", "e00-01"),
            )
            self.assertEqual(
                spec["in_page_fragment_redirects"]["00_math-foundations.html"]["e00-01"],
                ("ex00_math.html", "e00-01"),
            )

    def test_run_portable_ci_profile_resolution_and_evergreen_partition(self):
        self.assertEqual(resolve_ci_profile("auto", {"workflow_stage": "zh_rewrite"}), "zh-dev")
        self.assertEqual(resolve_ci_profile("auto", {"workflow_stage": "bilingual_release"}), "full-release")
        self.assertEqual(resolve_ci_profile("full-release", {"workflow_stage": "zh_rewrite"}), "full-release")
        self.assertEqual(resolve_ci_profile("zh-dev", {"workflow_stage": "bilingual_release"}), "zh-dev")

        evergreen = discover_evergreen_test_modules()
        self.assertIn("tests.test_toolchain_and_manifest", evergreen)
        self.assertIn("tests.test_style_lint_thresholds", evergreen)
        self.assertIn("tests.test_codes_ch00", evergreen)
        self.assertIn("test_paper_readings.py", PHASE_BC_RELEASE_ONLY_TESTS)
        for c_only in PHASE_BC_RELEASE_ONLY_TESTS:
            self.assertNotIn(f"tests.{Path(c_only).stem}", evergreen)
        self.assertFalse(should_run_legacy_phase2_conservation({"v2_architecture": {"edition": "2.0"}}))
        self.assertTrue(should_run_legacy_phase2_conservation({}))

    def test_reports_directory_exact_21_ledger_conservation(self):
        """Strictly lock the 21 tracked files under reports/ (13 core ledgers + 8 Phase 2 JSONs)."""
        repo_root = Path(__file__).resolve().parents[1]
        reports_dir = repo_root / "reports"
        expected_core_ledgers = frozenset(
            {
                "benchmark_followup.tsv",
                "benchmark_sources.json",
                "bilingual_conditions.tsv",
                "bilingual_readings.json",
                "catalog_readings.tsv",
                "claim_readings.json",
                "paper_readings.tsv",
                "quant_part1_data.json",
                "quant_part2_data.json",
                "reference_titles.json",
                "replay_duplex.json",
                "snapshots/2026-12.json",
                "upstream_readings.json",
            }
        )
        expected_phase2_jsons = frozenset(
            {
                "carbon_phase2_chapter_mapping_2026-12-21.json",
                "phase2_batch2_approved_deltas.json",
                "phase2_batch3_approved_deltas.json",
                "phase2_batch5_approved_deltas.json",
                "phase2_conservation_baseline_2996be9.json",
                "phase2_conservation_batch2.json",
                "phase2_conservation_batch3.json",
                "phase2_conservation_batch5.json",
            }
        )
        self.assertEqual(len(expected_core_ledgers), 13)
        self.assertEqual(len(expected_phase2_jsons), 8)
        expected_all = expected_core_ledgers | expected_phase2_jsons
        self.assertEqual(len(expected_all), 21)

        actual_files = {
            p.relative_to(reports_dir).as_posix()
            for p in reports_dir.rglob("*")
            if p.is_file() and not p.name.startswith("._") and p.name != ".DS_Store"
        }
        missing = sorted(expected_all - actual_files)
        unexpected = sorted(actual_files - expected_all)
        self.assertEqual(
            actual_files,
            expected_all,
            f"reports/ ledger set drifted (missing={missing}, unexpected={unexpected})",
        )
        for rel in sorted(expected_all):
            self.assertGreater((reports_dir / rel).stat().st_size, 0, f"Empty ledger: reports/{rel}")

    def test_optional_gpu_handbooks_dependency_and_bundled_audio_floor(self):
        repo_root = Path(__file__).resolve().parents[1]
        pyproject = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))
        opt_deps = pyproject["project"].get("optional-dependencies", {})
        self.assertEqual(opt_deps.get("gpu-handbooks"), ["torch", "torchaudio"])

        floors = quality_floors(load_manifest())
        self.assertGreaterEqual(floors["min_audio_wavs"], 112)
        self.assertGreaterEqual(floors["min_bundled_audio_wavs"], 162)

    def test_run_portable_ci_wires_svg_kit_and_figure_layout_gates(self):
        from unittest import mock
        from scripts import run_portable_ci

        recorded: list[tuple[str, list[str]]] = []
        with (
            mock.patch.object(run_portable_ci, "run_step", side_effect=lambda lbl, cmd: recorded.append((lbl, list(cmd)))),
            mock.patch.object(run_portable_ci, "run_lockfile_verify", return_value=None),
            mock.patch.object(
                run_portable_ci,
                "canonical_figure_layout_font_status",
                return_value=(True, "canonical authoring fonts active"),
            ),
        ):
            rc = run_portable_ci.main(["--profile", "full-release"])
        self.assertEqual(rc, 0)
        cmds = [cmd for _lbl, cmd in recorded]
        self.assertTrue(
            any("scripts/svg_kit/build_all.py" in cmd and "--check" in cmd for cmd in cmds),
            "full-release CI must run scripts/svg_kit/build_all.py --check",
        )
        self.assertTrue(
            any(
                "scripts/audit_figure_layout.py" in cmd
                and "--lang" in cmd
                and "both" in cmd
                and "--fail-on-error" in cmd
                for cmd in cmds
            ),
            "full-release CI must run scripts/audit_figure_layout.py --lang both --fail-on-error when canonical fonts are available",
        )

        # On headless CI runners missing the canonical authoring font stack, portable CI skips
        # only the font-metric live re-render audit unless --require-figure-layout-audit is set.
        recorded_headless: list[tuple[str, list[str]]] = []
        with (
            mock.patch.object(run_portable_ci, "run_step", side_effect=lambda lbl, cmd: recorded_headless.append((lbl, list(cmd)))),
            mock.patch.object(run_portable_ci, "run_lockfile_verify", return_value=None),
            mock.patch.object(
                run_portable_ci,
                "canonical_figure_layout_font_status",
                return_value=(False, "missing primary CJK 'PingFang SC'"),
            ),
        ):
            rc_headless = run_portable_ci.main(["--profile", "full-release"])
        self.assertEqual(rc_headless, 0)
        headless_cmds = [cmd for _lbl, cmd in recorded_headless]
        self.assertTrue(
            any("scripts/svg_kit/build_all.py" in cmd and "--check" in cmd for cmd in headless_cmds),
            "headless full-release CI must still run scripts/svg_kit/build_all.py --check",
        )
        self.assertFalse(
            any("scripts/audit_figure_layout.py" in cmd for cmd in headless_cmds),
            "headless CI without canonical authoring fonts should skip live matplotlib layout re-render",
        )

        with (
            mock.patch.object(run_portable_ci, "run_step", side_effect=lambda lbl, cmd: None),
            mock.patch.object(run_portable_ci, "run_lockfile_verify", return_value=None),
            mock.patch.object(
                run_portable_ci,
                "canonical_figure_layout_font_status",
                return_value=(False, "missing primary CJK 'PingFang SC'"),
            ),
        ):
            with self.assertRaises(SystemExit) as ctx:
                run_portable_ci.main(["--profile", "full-release", "--require-figure-layout-audit"])
        self.assertIn("canonical authoring font stack unavailable", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
