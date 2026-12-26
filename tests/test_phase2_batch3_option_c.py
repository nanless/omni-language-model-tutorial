"""Positive and adversarial regression tests for Phase 2 Batch 3 (Merged Option C v2.5, 26 chapters)."""
from __future__ import annotations

import ast
import copy
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

from scripts import legacy_redirects as lr
from scripts import manifest_utils as mu
from scripts import portable_figure_report_checks as pfrc
from scripts import relocate_evidence_lines as reloc
from scripts import review_evidence as rev_ev
from scripts import verify_phase2_conservation as vpc
from scripts.check_exercise_catalog import suites

ROOT = Path(__file__).resolve().parents[1]

FROZEN_2996BE9_SHA256 = "139a89c2e8f121a6fa9c6a6a5391cece1640d7192c8d1a1fa18cfd3007b20cb7"


class TestPhase2Batch3OptionCStructure(unittest.TestCase):
    """Verify Option C v2.5 26-chapter structure, Ch00->Ch13 RL relocation, and Ch10->Ch12+Ch13 split."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.manifest = mu.load_manifest()
        cls.chapters = cls.manifest["chapters"]
        cls.by_id = {c["id"]: c for c in cls.chapters}
        cls.by_file = {c["file"]: c for c in cls.chapters}

    def test_26_bilingual_chapters_monotonic_numbering_and_code_pkg_decoupling(self) -> None:
        self.assertEqual(len(self.chapters), 26)
        self.assertEqual(self.manifest["quality_floors"]["min_chapters"], 26)

        expected_sequence = [
            ("overview", -2, "00_overview.md", None),
            ("quickstart", -1, "00a_quickstart.md", "ch00"),
            ("ch00", 0, "00_math-foundations.md", "ch00"),
            ("ch01", 1, "01_problem-definition.md", "ch01"),
            ("ch02", 2, "02_acoustic-frontends-ssl.md", "ch02"),
            ("ch03", 3, "03_neural-codecs-tokenizers.md", "ch03"),
            ("ch04", 4, "04_asr-translation-speaker.md", "ch05"),
            ("ch05", 5, "05_tts-speech-generation.md", "ch06"),
            ("ch06", 6, "06_multistream-omni-architectures.md", "ch04"),
            ("ch07", 7, "07_audio-understanding-reasoning.md", "ch07"),
            ("ch08", 8, "08_music-sfx-av-generation.md", "ch08"),
            ("ch09", 9, "09_full-duplex-dialogue.md", "ch11"),
            ("ch10", 10, "10_voice-agent-engineering.md", "ch12"),
            ("ch11", 11, "11_data-engineering-and-multimodal-pretraining.md", "ch09"),
            ("ch12", 12, "12_multimodal-sft-and-preference.md", "ch10"),
            ("ch13", 13, "13_audio-reinforcement-learning.md", "ch10"),
            ("ch14", 14, "14_streaming-serving-edge.md", "ch13"),
            ("ch15", 15, "15_evaluation-benchmarks-selection.md", "ch14"),
            ("ch16", 16, "16_safety-watermarking-privacy.md", "ch17"),
            ("ch17", 17, "17_continuous-and-diffusion-audio-lm.md", "ch16"),
            ("ch18", 18, "18_spatial-array-enhancement-bridge.md", "ch15"),
            ("ch19", 19, "19_embodied-av-avatars-gui-agents.md", "ch18"),
            ("ch20", 20, "20_clinical-neuro-and-scientific-acoustics.md", "ch19"),
            ("appendix_a", 21, "21_appendix-symbols-math.md", "appendix_a"),
            ("appendix_b", 22, "22_appendix-guide.md", "appendix_b"),
            ("appendix_c", 23, "23_appendix-advanced-math.md", "appendix_c"),
        ]
        actual_sequence = [
            (c["id"], c["topic_no"], c["file"], c["code_pkg"])
            for c in self.chapters
        ]
        self.assertEqual(actual_sequence, expected_sequence)

        for folder in ("chapters", "chapters_en"):
            disk_files = sorted(p.name for p in (ROOT / folder).glob("*.md"))
            self.assertEqual(len(disk_files), 26, folder)
            self.assertEqual(disk_files, sorted(c["file"] for c in self.chapters))

    def test_ch00_sec_0_2_6_relocated_to_ch13_sec_13_1_and_old_ch10_split_cleanly(self) -> None:
        for folder in ("chapters", "chapters_en"):
            ch00 = (ROOT / folder / "00_math-foundations.md").read_text(encoding="utf-8")
            ch12 = (ROOT / folder / "12_multimodal-sft-and-preference.md").read_text(encoding="utf-8")
            ch13 = (ROOT / folder / "13_audio-reinforcement-learning.md").read_text(encoding="utf-8")

            # Ch00 slimmed to 12 equation tags (0-1..12) and 8 exercises (E00-01..08), zero #sec-0-2-6 left behind
            self.assertNotIn('name="sec-0-2-6"', ch00)
            self.assertNotIn('id="sec-0-2-6"', ch00)
            self.assertEqual(re.findall(r"\\tag\{([^}]+)\}", ch00), [f"0-{i}" for i in range(1, 13)])
            self.assertIn("13_audio-reinforcement-learning.md#sec-13-1", ch00)

            # Ch12 holds 12 tags (12-1..12) and 10 exercises (E12-01..10)
            self.assertEqual(re.findall(r"\\tag\{([^}]+)\}", ch12), [f"12-{i}" for i in range(1, 13)])
            self.assertEqual(
                sorted(set(re.findall(r'<a id="(e12-\d{2})"></a>', ch12))),
                [f"e12-{i:02d}" for i in range(1, 11)],
            )

            # Ch13 holds 17 tags (13-1..11, 13-11a/b, 13-12..15) with relocated §13.1 (Eq. 13-1..3) and 8 exercises (E13-01..08)
            expected_ch13_tags = [f"13-{i}" for i in range(1, 12)] + ["13-11a", "13-11b"] + [f"13-{i}" for i in range(12, 16)]
            self.assertEqual(re.findall(r"\\tag\{([^}]+)\}", ch13), expected_ch13_tags)
            self.assertRegex(ch13, r'(?:name|id)=["\']sec-13-1["\']')
            self.assertEqual(
                sorted(set(re.findall(r'<a id="(e13-\d{2})"></a>', ch13))),
                [f"e13-{i:02d}" for i in range(1, 9)],
            )

    def test_28_flat_1hop_redirects_restored_canonicals_and_cli_bidirectional_aliases(self) -> None:
        spec = lr.load_redirect_spec()
        active = spec["active_redirects"]
        in_page = spec["in_page_fragment_redirects"]
        self.assertEqual(len(active), 28)

        # Restored canonical filenames MUST NOT be overwritten by legacy redirects
        for restored in (
            "09_full-duplex-dialogue.html",
            "10_voice-agent-engineering.html",
            "16_safety-watermarking-privacy.html",
        ):
            self.assertNotIn(restored, active)

        # Cross-split fragment routes from old 10_sft-preference-and-audio-rl.html -> 12_* and 13_*
        ch10_old = active["10_sft-preference-and-audio-rl.html"]
        self.assertEqual(ch10_old["default"], "12_multimodal-sft-and-preference.html")
        self.assertEqual(ch10_old["parsed_fragments"]["e10-10"], ("12_multimodal-sft-and-preference.html", "e12-10"))
        self.assertEqual(ch10_old["parsed_fragments"]["e10-11"], ("13_audio-reinforcement-learning.html", "e13-01"))
        self.assertEqual(ch10_old["parsed_fragments"]["e10-18"], ("13_audio-reinforcement-learning.html", "e13-08"))

        # In-page fragment redirect for relocated Ch00 §0.2.6 & Eq. 0-13..15
        ch00_inpage = in_page["00_math-foundations.html"]
        self.assertEqual(ch00_inpage["sec-0-2-6"], ("13_audio-reinforcement-learning.html", "sec-13-1"))
        self.assertEqual(ch00_inpage["eq-0-13"], ("13_audio-reinforcement-learning.html", "eq-13-1"))
        self.assertEqual(ch00_inpage["eq-0-15"], ("13_audio-reinforcement-learning.html", "eq-13-3"))

        # CLI bidirectional aliases across split ch10 and moved packages
        regs = {cli.chapter_id: cli for _, cli in suites()}
        self.assertIn("E10-01", regs["ch10"].spec_map["E12-01"].aliases)
        self.assertIn("E10-11", regs["ch10"].spec_map["E13-01"].aliases)
        self.assertIn("E11-01", regs["ch11"].spec_map["E09-01"].aliases)
        self.assertIn("E12-01", regs["ch12"].spec_map["E10-01"].aliases)
        self.assertIn("E09-01", regs["ch09"].spec_map["E11-01"].aliases)
        self.assertIn("E19-01", regs["ch19"].spec_map["E20-01"].aliases)


class TestPhase2Batch3ConservationAndCatalogLocks(unittest.TestCase):
    """Positive and negative adversarial tests for Batch 3 conservation, catalog_locks, and AST decouplers."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.b0_bytes = (ROOT / "reports/phase2_conservation_baseline_2996be9.json").read_bytes()
        cls.b0 = json.loads(cls.b0_bytes.decode("utf-8"))
        cls.b2 = json.loads((ROOT / "reports/phase2_conservation_batch2.json").read_text(encoding="utf-8"))
        cls.d2 = json.loads((ROOT / "reports/phase2_batch2_approved_deltas.json").read_text(encoding="utf-8"))
        cls.b3 = json.loads((ROOT / "reports/phase2_conservation_batch3.json").read_text(encoding="utf-8"))
        cls.d3 = json.loads((ROOT / "reports/phase2_batch3_approved_deltas.json").read_text(encoding="utf-8"))
        cls.b5 = json.loads((ROOT / "reports/phase2_conservation_batch5.json").read_text(encoding="utf-8"))
        cls.d5 = json.loads((ROOT / "reports/phase2_batch5_approved_deltas.json").read_text(encoding="utf-8"))
        cls.mapping = json.loads((ROOT / "reports/carbon_phase2_chapter_mapping_2026-12-21.json").read_text(encoding="utf-8"))

    def test_historical_snapshots_untouched_and_batch3_dual_conservation_passes(self) -> None:
        self.assertEqual(hashlib.sha256(self.b0_bytes).hexdigest(), FROZEN_2996BE9_SHA256)
        for snap_name, snap in (("b0", self.b0), ("b2", self.b2), ("b3", self.b3), ("b5", self.b5)):
            self.assertEqual(
                snap["fingerprint_sha256"],
                vpc.compute_payload_fingerprint(snap),
                f"Fingerprint mismatch on {snap_name}",
            )
        self.assertEqual(vpc._validate_approved_deltas(self.d2, self.b0, self.b2), [])
        self.assertEqual(vpc._validate_approved_deltas(self.d3, self.b0, self.b3), [])
        self.assertEqual(vpc._validate_approved_deltas(self.d5, self.b0, self.b5), [])

        # Live Batch 5 (2026-12-25) passes both baseline self-lock and migration vs frozen 2996be9 + d5 anchor
        self.assertEqual(vpc.verify_conservation(ROOT, self.b5, mode="baseline"), [])
        self.assertEqual(
            vpc.verify_conservation(
                ROOT, self.b0, mode="migration", mapping_json=self.mapping, approved_deltas=self.d5
            ),
            [],
        )

        # Evidence ledgers pass live checks
        reloc_res = reloc.relocate_workspace(ROOT, mode="check")
        self.assertEqual(reloc_res.status, "ok")
        self.assertEqual(len(reloc_res.errors), 0)

    def test_catalog_locks_negative_tamper_cases_fail_closed(self) -> None:
        # 1. Dropping a required catalog_lock entry must fail closed
        missing_d82 = copy.deepcopy(self.d3)
        missing_d82["catalog_readings"].remove("D82")
        del missing_d82["catalog_locks"]["D82"]
        errs = vpc.verify_conservation(
            ROOT, self.b0, mode="migration", mapping_json=self.mapping, approved_deltas=missing_d82, extracted_state=self.b3
        )
        self.assertTrue(
            any("unapproved reading_sha256 mutation on D82" in e for e in errs),
            errs,
        )

        # 2. Bare catalog_readings without catalog_locks must fail closed
        bare_cat = copy.deepcopy(self.d3)
        del bare_cat["catalog_locks"]
        errs_bare = vpc._validate_approved_deltas(bare_cat, self.b0, self.b3)
        self.assertTrue(any("requires matching approved_deltas['catalog_locks']" in e for e in errs_bare), errs_bare)

        # 3. Mismatched catalog_readings vs catalog_locks keys must fail closed
        mismatch_keys = copy.deepcopy(self.d3)
        mismatch_keys["catalog_readings"] = ["D82"]
        errs_keys = vpc._validate_approved_deltas(mismatch_keys, self.b0, self.b3)
        self.assertTrue(any("must match approved_deltas['catalog_readings'] exactly" in e for e in errs_keys), errs_keys)

        # 4. Wrong old_reading_sha256 or mutated catalog entry name must fail closed
        bad_old = copy.deepcopy(self.d3)
        bad_old["catalog_locks"]["D82"]["old_reading_sha256"] = "f" * 64
        errs_old = vpc._validate_approved_deltas(bad_old, self.b0, self.b3)
        self.assertTrue(any("old_reading_sha256" in e for e in errs_old), errs_old)

        bad_name = copy.deepcopy(self.d3)
        bad_name["catalog_locks"]["D82"]["name"] = "TamperedCatalogName"
        errs_name = vpc._validate_approved_deltas(bad_name, self.b0, self.b3)
        self.assertTrue(any(".name" in e for e in errs_name), errs_name)

        # 5. Unapproved mutation on an unlocked catalog row (e.g. D01) must fail closed
        st_unlocked_mut = copy.deepcopy(self.b3)
        st_unlocked_mut["evidence_locks"]["catalog_readings"][0]["reading_sha256"] = "e" * 64
        errs_d01 = vpc.verify_conservation(
            ROOT, self.b0, mode="migration", mapping_json=self.mapping, approved_deltas=self.d3, extracted_state=st_unlocked_mut
        )
        self.assertTrue(any("unapproved reading_sha256 mutation" in e for e in errs_d01), errs_d01)

        # 6. Drift from pinned catalog_locks reading_sha256 on D82 must fail closed
        st_d82_drift = copy.deepcopy(self.b3)
        for r in st_d82_drift["evidence_locks"]["catalog_readings"]:
            if r["id"] == "D82":
                r["reading_sha256"] = "1" * 64
        errs_drift = vpc.verify_conservation(
            ROOT, self.b0, mode="migration", mapping_json=self.mapping, approved_deltas=self.d3, extracted_state=st_d82_drift
        )
        self.assertTrue(any("drifted from pinned catalog_locks entry" in e for e in errs_drift), errs_drift)

    def test_portable_figure_cli_renumbered_ast_verifier_rejects_tamper(self) -> None:
        # Unmodified Batch 3 CLI-renumbered generator facades still match their pinned digests exactly
        for rel_path in (
            "codes/chapters/ch00/cli_runner.py",
            "codes/chapters/ch15/chapter15_experiments.py",
        ):
            emb_sha, live_sha, _ast_sha = pfrc._PINNED_BATCH3_CLI_RENUMBERED_INPUTS[rel_path]
            full_p = ROOT / rel_path
            ok, got_sha = pfrc._generator_input_matches(rel_path, emb_sha, full_p, None)
            self.assertTrue(ok, rel_path)
            self.assertEqual(got_sha, live_sha)

        # Whole-module canonical AST verifier accepts exact live verify_gate3.py AST and rejects ANY tamper or stale pin
        gate3_path = ROOT / "codes/chapters/appendix_c/verify_gate3.py"
        orig_src = gate3_path.read_text(encoding="utf-8")
        live_ast_sha = hashlib.sha256(
            pfrc._canonical_ast_repr(ast.parse(orig_src)).encode("utf-8")
        ).hexdigest()
        self.assertTrue(pfrc._whole_module_matches_pinned_ast(gate3_path, live_ast_sha))
        _, _, stale_batch3_ast = pfrc._PINNED_BATCH3_CLI_RENUMBERED_INPUTS["codes/chapters/appendix_c/verify_gate3.py"]
        self.assertFalse(pfrc._whole_module_matches_pinned_ast(gate3_path, stale_batch3_ast))

        # Mutating even a single numeric constant or statement in verify_gate3.py must fail closed
        with tempfile.TemporaryDirectory() as td:
            tampered = Path(td) / "verify_gate3.py"
            tampered.write_text(orig_src + "\n_TAMPER = 1\n", encoding="utf-8")
            self.assertFalse(pfrc._whole_module_matches_pinned_ast(tampered, live_ast_sha))
            self.assertFalse(pfrc._whole_module_matches_pinned_ast(tampered, stale_batch3_ast))

    def test_wave4_red_team_track1_track2_track3_regressions(self) -> None:
        """Regression coverage for Wave 4 independent 3-track Red-Team findings."""
        # Track 1: Ch00 §0.3.1 consumer links & 12-equation index, Ch09 linear EN handoff
        ch00_zh = (ROOT / "chapters/00_math-foundations.md").read_text(encoding="utf-8")
        ch00_en = (ROOT / "chapters_en/00_math-foundations.md").read_text(encoding="utf-8")
        self.assertIn("式 (0-10)–(0-12)", ch00_zh)
        self.assertIn("Eqs. (0-10)–(0-12)", ch00_en)
        self.assertIn("归口[第 13 章 §13.1](13_audio-reinforcement-learning.md#sec-13-1)", ch00_zh)
        self.assertIn("[Chapter 13 §13.1](13_audio-reinforcement-learning.md#sec-13-1)", ch00_en)
        self.assertIn("| 第 1、2、3、10、14、18、20 章 |", ch00_zh)
        self.assertIn("| Chs. 1, 2, 3, 10, 14, 18, 20 |", ch00_en)

        ch09_en = (ROOT / "chapters_en/09_full-duplex-dialogue.md").read_text(encoding="utf-8")
        self.assertNotIn("Next-Step Reading Guide (`Ch11 → Ch09 → Ch12–13 → Ch10`)", ch09_en)
        self.assertIn("Next Chapter Navigation", ch09_en[-10000:])
        self.assertIn("10_voice-agent-engineering.md", ch09_en[-10000:])

        # Track 2: Glossary zero multi-digit §new.old corruptions, explicit #sec-N anchors, EN landing parity
        gl_txt = (ROOT / "docs/glossary.md").read_text(encoding="utf-8")
        self.assertEqual(re.findall(r"§\d+\.\d{2,}", gl_txt), [])
        for rel, anchors in [
            ("chapters/00_overview.md", ["sec-1", "sec-2", "sec-3", "sec-5"]),
            ("chapters_en/00_overview.md", ["sec-1", "sec-2", "sec-3", "sec-5"]),
            ("chapters/00a_quickstart.md", ["sec-1", "sec-2", "sec-3"]),
            ("chapters_en/00a_quickstart.md", ["sec-1", "sec-2", "sec-3"]),
            ("codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md", ["sec-2-4"]),
            ("codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md", ["sec-2-4"]),
        ]:
            doc = (ROOT / rel).read_text(encoding="utf-8")
            for a in anchors:
                self.assertIn(f'<a name="{a}"></a>', doc, f"{rel} missing {a}")

        en_home = (ROOT / "scripts/course_home_en/index.html").read_text(encoding="utf-8")
        self.assertIn("26 Chapters + 8 Handbooks", en_home)
        self.assertIn("05 · Ch 11–14", en_home)
        self.assertIn('href="17_continuous-and-diffusion-audio-lm.html">Ch 17–20 Frontiers', en_home)

        # Track 3: 11_sft-preference-and-audio-rl.html 2-gen deep-link eq/e split & fail-closed conservation checks
        lr = json.loads((ROOT / "scripts/legacy_redirects.json").read_text(encoding="utf-8"))
        f11 = lr["redirects"]["11_sft-preference-and-audio-rl.html"]["fragments"]
        self.assertEqual(f11["eq-11-1"], "eq-12-1")
        self.assertEqual(f11["eq-11-13"], "13_audio-reinforcement-learning.html#eq-13-4")
        self.assertEqual(f11["e11-01"], "e12-01")
        self.assertEqual(f11["e11-11"], "13_audio-reinforcement-learning.html#e13-01")

        # Track 3 negative tamper 1: extracted_state with fake matching catalog_locks+state digest vs live disk TSV must fail closed
        fake_sha = "2" * 64
        d_fake_cat = copy.deepcopy(self.d3)
        d_fake_cat["catalog_locks"]["D82"]["reading_sha256"] = fake_sha
        st_fake_cat = copy.deepcopy(self.b3)
        for r in st_fake_cat["evidence_locks"]["catalog_readings"]:
            if r["id"] == "D82":
                r["reading_sha256"] = fake_sha
        errs_disk_cat = vpc.verify_conservation(
            ROOT, self.b0, mode="migration", mapping_json=self.mapping, approved_deltas=d_fake_cat, extracted_state=st_fake_cat
        )
        self.assertTrue(any("cryptographic reading_sha256 mismatch" in e for e in errs_disk_cat), errs_disk_cat)

        # Track 3 negative tamper 2: non-empty exercises/claims/paper_readings without matching *_locks must fail closed
        for list_k, lock_k in [("exercises", "exercise_locks"), ("claims", "claim_locks"), ("paper_readings", "paper_locks")]:
            d_nolock = copy.deepcopy(self.d3)
            del d_nolock[lock_k]
            errs_nl = vpc._validate_approved_deltas(d_nolock, self.b0, self.b3)
            self.assertTrue(any(f"requires matching approved_deltas['{lock_k}']" in e for e in errs_nl), (list_k, errs_nl))

        # Track 3 negative tamper 3: unknown extra field inside lock entries must fail closed
        d_extra = copy.deepcopy(self.d3)
        d_extra["catalog_locks"]["D82"]["unexpected_field"] = True
        errs_exk = vpc._validate_approved_deltas(d_extra, self.b0, self.b3)
        self.assertTrue(any("unknown keys" in e for e in errs_exk), errs_exk)


if __name__ == "__main__":
    unittest.main()
