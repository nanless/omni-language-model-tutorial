"""Adversarial unit tests for Phase 2 conservation baselines (2996be9 & Batch 2) and verifier."""
from __future__ import annotations

import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import unittest
from unittest import mock

from scripts import verify_phase2_conservation as vpc
from scripts.manifest_utils import load_manifest as _load_manifest

ROOT = Path(__file__).resolve().parents[1]
IS_V2_REFACTOR = bool(_load_manifest(ROOT).get("v2_architecture"))
IS_V3_ACTIVE = bool(_load_manifest(ROOT).get("v3_architecture", {}).get("active"))
BASELINE_2996BE9_PATH = ROOT / "reports/phase2_conservation_baseline_2996be9.json"
BATCH2_SNAPSHOT_PATH = ROOT / "reports/phase2_conservation_batch2.json"
BATCH2_DELTAS_PATH = ROOT / "reports/phase2_batch2_approved_deltas.json"
BATCH3_SNAPSHOT_PATH = ROOT / "reports/phase2_conservation_batch3.json"
BATCH3_DELTAS_PATH = ROOT / "reports/phase2_batch3_approved_deltas.json"
BATCH5_SNAPSHOT_PATH = ROOT / "reports/phase2_conservation_batch5.json"
BATCH5_DELTAS_PATH = ROOT / "reports/phase2_batch5_approved_deltas.json"
MAPPING_PATH = ROOT / "reports/carbon_phase2_chapter_mapping_2026-12-21.json"

FROZEN_2996BE9_BASELINE_FILE_SHA256 = "139a89c2e8f121a6fa9c6a6a5391cece1640d7192c8d1a1fa18cfd3007b20cb7"


_OVERLAY_SKIP_TOP_DIRS = frozenset({
    ".git",
    "__pycache__",
    ".venv",
    "venv",
    "dist",
    "site",
    "site_en",
    "node_modules",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".agents",
    ".dsh-meow",
})


def _make_overlay_repo(tmp_dir: Path, mutable_rel_paths: list[str]) -> Path:
    """Create a fast symlink overlay of ROOT (with safe copy fallback when symlinks are unavailable)."""
    mutable_set = {Path(p).as_posix() for p in mutable_rel_paths}
    mutable_ancestors: set[str] = set()
    for rel in mutable_set:
        parts = Path(rel).parts
        for k in range(1, len(parts)):
            mutable_ancestors.add(Path(*parts[:k]).as_posix())

    can_symlink = True
    copy_ignore = shutil.ignore_patterns("__pycache__", "._*", ".git", "*.pyc")

    def _populate(src_dir: Path, dst_dir: Path, rel_prefix: str) -> None:
        nonlocal can_symlink
        dst_dir.mkdir(parents=True, exist_ok=True)
        for entry in src_dir.iterdir():
            if entry.name in (".git", "__pycache__") or entry.name.startswith("._"):
                continue
            rel = f"{rel_prefix}/{entry.name}" if rel_prefix else entry.name
            if not rel_prefix and entry.name in _OVERLAY_SKIP_TOP_DIRS and rel not in mutable_set and rel not in mutable_ancestors:
                continue
            dst_entry = dst_dir / entry.name
            if rel in mutable_set and entry.is_file():
                dst_entry.write_bytes(entry.read_bytes())
            elif rel in mutable_ancestors and entry.is_dir():
                _populate(entry, dst_entry, rel)
            else:
                if can_symlink:
                    try:
                        os.symlink(entry, dst_entry, target_is_directory=entry.is_dir())
                        continue
                    except (OSError, NotImplementedError):
                        can_symlink = False
                if entry.is_dir():
                    shutil.copytree(entry, dst_entry, ignore=copy_ignore)
                else:
                    shutil.copy2(entry, dst_entry)

    overlay = tmp_dir / "repo"
    _populate(ROOT, overlay, "")
    return overlay


class TestPhase2Conservation(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.baseline_2996be9_bytes = BASELINE_2996BE9_PATH.read_bytes()
        cls.baseline_2996be9 = json.loads(cls.baseline_2996be9_bytes.decode("utf-8"))
        cls.batch2_snapshot = json.loads(BATCH2_SNAPSHOT_PATH.read_text(encoding="utf-8"))
        cls.batch2_deltas = json.loads(BATCH2_DELTAS_PATH.read_text(encoding="utf-8"))
        cls.batch3_snapshot = json.loads(BATCH3_SNAPSHOT_PATH.read_text(encoding="utf-8"))
        cls.batch3_deltas = json.loads(BATCH3_DELTAS_PATH.read_text(encoding="utf-8"))
        cls.batch5_snapshot = json.loads(BATCH5_SNAPSHOT_PATH.read_text(encoding="utf-8"))
        cls.batch5_deltas = json.loads(BATCH5_DELTAS_PATH.read_text(encoding="utf-8"))
        cls.mapping = json.loads(MAPPING_PATH.read_text(encoding="utf-8"))
        # Under v2_architecture, preserve historical archive integrity & verifier adversarial tests
        # against the frozen Batch 5 snapshot without locking live v2.0 chapters to 1.x byte hashes.
        cls.clean_state = (
            copy.deepcopy(cls.batch5_snapshot)
            if IS_V2_REFACTOR
            else vpc.extract_repo_state(ROOT)
        )

    def _verify_both_modes_fail(self, repo: Path, expected_substring: str | None = None) -> None:
        """Verify mutated repo fails BOTH Batch 2 exact baseline mode AND 2996be9 migration+deltas mode."""
        state = vpc.extract_repo_state(repo)
        checks = [
            ("batch5_baseline", self.batch5_snapshot, "baseline", None),
            ("2996be9_migration", self.baseline_2996be9, "migration", self.batch5_deltas),
        ]
        for label, base_obj, mode, deltas in checks:
            errs = vpc.verify_conservation(
                repo,
                base_obj,
                mode=mode,
                mapping_json=self.mapping,
                approved_deltas=deltas,
                extracted_state=state,
            )
            self.assertTrue(errs, f"Expected failure in {label} (mode={mode}), got PASS")
            if expected_substring is not None:
                self.assertTrue(
                    any(expected_substring.lower() in e.lower() for e in errs),
                    f"Expected {expected_substring!r} in {label} errors, got {errs}",
                )

    def test_baselines_untampered_counts_and_batch2_conservation(self) -> None:
        # 1. Verify frozen 2996be9 baseline file was NEVER hand-edited or tampered with
        self.assertTrue(BASELINE_2996BE9_PATH.is_file())
        self.assertEqual(
            hashlib.sha256(self.baseline_2996be9_bytes).hexdigest(),
            FROZEN_2996BE9_BASELINE_FILE_SHA256,
            "reports/phase2_conservation_baseline_2996be9.json must remain byte-for-byte immutable!",
        )
        for snap_name, snap in (("2996be9", self.baseline_2996be9), ("batch2", self.batch2_snapshot)):
            self.assertEqual(
                snap["fingerprint_sha256"],
                vpc.compute_payload_fingerprint(snap),
                f"Fingerprint mismatch on {snap_name}",
            )
            sc = snap["summary_counts"]
            self.assertEqual(sc["chapters_zh"], 25)
            self.assertEqual(sc["chapters_en"], 25)
            self.assertEqual(sc["research_handbooks_zh"], 8)
            self.assertEqual(sc["research_handbooks_en"], 8)
            self.assertEqual(sc["browser_labs"], 6)
            self.assertEqual(sc["equation_tags_total_zh"], 549)
            self.assertEqual(sc["equation_tags_numeric_zh"], 548)
            self.assertEqual(sc["equation_tags_symbolic_zh"], 1)
            self.assertEqual(sc["equation_tags_total_en"], 549)
            self.assertEqual(sc["exercises_zh"], 338)
            self.assertEqual(sc["exercises_en"], 338)
            self.assertEqual(sc["student_stub_files"], 20)
            self.assertEqual(sc["student_todos"], 48)
            self.assertEqual(sc["figures_zh"], 169)
            self.assertEqual(sc["figures_en"], 169)
            self.assertEqual(sc["quant_reports"], 99)
            self.assertEqual(sc["audio_synthetic_manifests"], 18)
            self.assertEqual(sc["audio_gain_groups"], 36)
            self.assertEqual(sc["audio_synthetic_wavs"], 112)
            self.assertEqual(sc["audio_recorded_wavs"], 9)
            self.assertEqual(sc["audio_total_wavs"], 121)
            self.assertEqual(sc["lockfile_repositories"], 251)
            self.assertEqual(sc["evidence_paper_readings"], 863)
            self.assertEqual(sc["evidence_catalog_readings"], 176)
            self.assertEqual(sc["evidence_claim_readings"], 92)
            self.assertEqual(sc["evidence_locks_total"], 1131)

        # 2. Positive checks: Batch 2 & Batch 3 deltas remain schema-valid AND live Batch 5 passes exact lock + migration vs 2996be9
        self.assertEqual(vpc._validate_approved_deltas(self.batch2_deltas, self.baseline_2996be9, self.batch2_snapshot), [])
        self.assertEqual(vpc._validate_approved_deltas(self.batch3_deltas, self.baseline_2996be9, self.batch3_snapshot), [])
        self.assertEqual(vpc._validate_approved_deltas(self.batch5_deltas, self.baseline_2996be9, self.batch5_snapshot), [])
        self.assertEqual(
            self.batch5_snapshot["fingerprint_sha256"],
            vpc.compute_payload_fingerprint(self.batch5_snapshot),
            "Fingerprint mismatch on batch5",
        )
        self.assertEqual(self.batch3_snapshot["summary_counts"]["chapters_zh"], 26)
        b5_sc = self.batch5_snapshot["summary_counts"]
        self.assertEqual(b5_sc["chapters_zh"], 26)
        self.assertEqual(b5_sc["chapters_en"], 26)
        self.assertEqual(b5_sc["equation_tags_total_zh"], 489)
        self.assertEqual(b5_sc["equation_tags_total_en"], 489)
        self.assertEqual(b5_sc["lockfile_repositories"], 268)
        self.assertEqual(b5_sc["browser_labs"], 14)
        self.assertEqual(b5_sc["evidence_locks_total"], 1070)
        if not IS_V2_REFACTOR:
            self.assertEqual(
                vpc.verify_conservation(
                    ROOT, self.batch5_snapshot, mode="baseline", mapping_json=self.mapping, extracted_state=self.clean_state
                ),
                [],
            )
            self.assertEqual(
                vpc.verify_conservation(
                    ROOT,
                    self.baseline_2996be9,
                    mode="migration",
                    mapping_json=self.mapping,
                    approved_deltas=self.batch5_deltas,
                    extracted_state=None,
                ),
                [],
            )

        # 3. Without approved_deltas, migration check vs 2996be9 MUST fail closed (no blanket chapter waivers!)
        errs_no_deltas = vpc.verify_conservation(
            ROOT,
            self.baseline_2996be9,
            mode="migration",
            mapping_json=self.mapping,
            approved_deltas=None,
            extracted_state=self.clean_state,
        )
        self.assertTrue(any("Exercise" in e for e in errs_no_deltas), errs_no_deltas)
        self.assertTrue(any("aria-prefix" in e for e in errs_no_deltas), errs_no_deltas)
        self.assertTrue(any("Browser lab" in e for e in errs_no_deltas), errs_no_deltas)
        self.assertTrue(any("equation_tags_total" in e for e in errs_no_deltas), errs_no_deltas)

        # 4. Baseline mode vs 2996be9 MUST fail closed because 04/05/06 moved
        errs_vs_old_base = vpc.verify_conservation(
            ROOT,
            self.baseline_2996be9,
            mode="baseline",
            mapping_json=self.mapping,
            extracted_state=self.clean_state,
        )
        self.assertTrue(any("Chapter file list or SHA-256 drifted" in e for e in errs_vs_old_base), errs_vs_old_base)

        # 5. Hand-editing a count in snapshot JSON without regenerating fingerprint_sha256 must fail closed
        tampered = copy.deepcopy(self.batch2_snapshot)
        tampered["summary_counts"]["exercises_zh"] = 337
        errs = vpc.verify_conservation(
            ROOT, tampered, mode="baseline", mapping_json=self.mapping, extracted_state=self.clean_state
        )
        self.assertTrue(any("fingerprint_sha256 tamper/mismatch" in e for e in errs), errs)

    @unittest.skipIf(IS_V2_REFACTOR, "1.x live-repo byte conservation lock superseded by v2_architecture")
    def test_adversarial_drop_numeric_or_symbolic_or_duplicate_equation_tag_fails(self) -> None:
        # 1. Drop 1 numeric tag (\tag{6-27}) in ZH new Ch 06 Multi-Stream
        with tempfile.TemporaryDirectory() as td:
            rel = "chapters/06_multistream-omni-architectures.md"
            repo = _make_overlay_repo(Path(td), [rel])
            p = repo / rel
            txt = p.read_text(encoding="utf-8")
            self.assertIn(r"\tag{6-27}", txt)
            p.write_text(txt.replace(r"\tag{6-27}", "", 1), encoding="utf-8")
            self._verify_both_modes_fail(repo, "equation_tags")

        # 2. Drop 1 symbolic tag (`\tag{c-k}`) in Appendix A
        with tempfile.TemporaryDirectory() as td:
            rels = ["chapters/21_appendix-symbols-math.md", "chapters_en/21_appendix-symbols-math.md"]
            repo = _make_overlay_repo(Path(td), rels)
            for rel in rels:
                p = repo / rel
                txt = p.read_text(encoding="utf-8")
                self.assertIn(r"\tag{c-k}", txt)
                p.write_text(txt.replace(r"\tag{c-k}", "tag-removed", 1), encoding="utf-8")
            self._verify_both_modes_fail(repo, "equation_tags_symbolic")

        # 3. Duplicate \tag{1-2} over \tag{1-1} in BOTH ZH and EN (keeping 549 total tags & math RHS unchanged!)
        with tempfile.TemporaryDirectory() as td:
            rels = ["chapters/01_problem-definition.md", "chapters_en/01_problem-definition.md"]
            repo = _make_overlay_repo(Path(td), rels)
            for rel in rels:
                p = repo / rel
                p.write_text(p.read_text(encoding="utf-8").replace(r"\tag{1-1}", r"\tag{1-2}", 1), encoding="utf-8")
            self._verify_both_modes_fail(repo, "Duplicate equation")

    @unittest.skipIf(IS_V2_REFACTOR, "1.x live-repo byte conservation lock superseded by v2_architecture")
    def test_adversarial_mutate_equation_rhs_keeping_549_tags_or_drop_untagged_math_fails(self) -> None:
        # 1. Mutate 1 equation RHS while keeping \tag{4-1} intact in relocated Ch 04 ASR
        with tempfile.TemporaryDirectory() as td:
            rel = "chapters/04_asr-translation-speaker.md"
            repo = _make_overlay_repo(Path(td), [rel])
            p = repo / rel
            txt = p.read_text(encoding="utf-8")
            mutated = re.sub(r"(\\tag\{4-1\})", r"+ 999999 \1", txt, count=1)
            self.assertNotEqual(txt, mutated)
            p.write_text(mutated, encoding="utf-8")
            self._verify_both_modes_fail(repo, "equation LaTeX")

        # 2. Drop 1 untagged display $$...$$ block in Appendix A
        with tempfile.TemporaryDirectory() as td:
            rel = "chapters/21_appendix-symbols-math.md"
            repo = _make_overlay_repo(Path(td), [rel])
            p = repo / rel
            txt = p.read_text(encoding="utf-8")

            def _drop_first_untagged(src: str) -> str:
                for m in re.finditer(r"\$\$(.+?)\$\$", vpc.mask_fenced_and_inline_code(src), flags=re.S):
                    if r"\tag{" not in src[m.start() : m.end()]:
                        return src[: m.start()] + "\n" + src[m.end() :]
                raise AssertionError("No untagged display block found")

            p.write_text(_drop_first_untagged(txt), encoding="utf-8")
            self._verify_both_modes_fail(repo, "Untagged display equation")

    @unittest.skipIf(IS_V2_REFACTOR, "1.x live-repo byte conservation lock superseded by v2_architecture")
    def test_adversarial_drop_or_replace_unapproved_or_approved_exercise_or_swap_answers_fails(self) -> None:
        rel = "chapters/04_asr-translation-speaker.md"

        # 1. Drop 1 exercise anchor (<a id="e04-01"></a>)
        with tempfile.TemporaryDirectory() as td:
            repo = _make_overlay_repo(Path(td), [rel])
            p = repo / rel
            txt = p.read_text(encoding="utf-8")
            self.assertIn('<a id="e04-01"></a>', txt)
            p.write_text(txt.replace('<a id="e04-01"></a>', "", 1), encoding="utf-8")
            self._verify_both_modes_fail(repo, "Exercise")

        # 2. Replace 1 UNAPPROVED exercise stem (E04-01) while keeping 14 approved_deltas active!
        with tempfile.TemporaryDirectory() as td:
            repo = _make_overlay_repo(Path(td), [rel])
            p = repo / rel
            txt = p.read_text(encoding="utf-8")
            mutated = re.sub(
                r"(####\s+E04-02[^\n]*\n+)(.+?)(\n+<details\b)",
                r"\1本题题干已被恶意替换为另一道完全无关的伪造问题。\3",
                txt,
                count=1,
                flags=re.S,
            )
            self.assertNotEqual(txt, mutated)
            p.write_text(mutated, encoding="utf-8")
            self._verify_both_modes_fail(repo, "exercise")

        # 3. Mutate 1 APPROVED exercise (E04-03 in exercise_locks) by 1 extra word — MUST ALSO FAIL CLOSED!
        with tempfile.TemporaryDirectory() as td:
            repo = _make_overlay_repo(Path(td), [rel])
            p = repo / rel
            txt = p.read_text(encoding="utf-8")
            mutated = re.sub(
                r"(####\s+E04-03[^\n]*\n+)",
                r"\1【未授权篡改词】",
                txt,
                count=1,
            )
            self.assertNotEqual(txt, mutated)
            p.write_text(mutated, encoding="utf-8")
            self._verify_both_modes_fail(repo, "exercise")
            mig_errs = vpc.verify_conservation(
                repo,
                self.baseline_2996be9,
                mode="migration",
                mapping_json=self.mapping,
                approved_deltas=self.batch2_deltas,
            )
            self.assertTrue(any("e04-03" in e for e in mig_errs), mig_errs)

        # 4. Swap final-answer <details> drawers between E04-01 and E04-02 (independent of document ordering)
        with tempfile.TemporaryDirectory() as td:
            repo = _make_overlay_repo(Path(td), [rel])
            p = repo / rel
            txt = p.read_text(encoding="utf-8")
            m1 = re.search(r'<a id="e04-01"></a>.*?(?=<a id="e\d{2}-\d{2}"></a>|\Z)', txt, flags=re.S)
            m2 = re.search(r'<a id="e04-02"></a>.*?(?=<a id="e\d{2}-\d{2}"></a>|\Z)', txt, flags=re.S)
            assert m1 and m2
            first_m, second_m = sorted((m1, m2), key=lambda m: m.start())
            d1 = list(re.finditer(r"<details\b[^>]*>.*?</details>", first_m.group(0), flags=re.S))
            d2 = list(re.finditer(r"<details\b[^>]*>.*?</details>", second_m.group(0), flags=re.S))
            self.assertTrue(d1 and d2)
            ans1 = d1[-1].group(0)
            ans2 = d2[-1].group(0)
            self.assertNotEqual(ans1, ans2)
            c1_swapped = first_m.group(0)[: d1[-1].start()] + ans2 + first_m.group(0)[d1[-1].end() :]
            c2_swapped = second_m.group(0)[: d2[-1].start()] + ans1 + second_m.group(0)[d2[-1].end() :]
            swapped_txt = (
                txt[: first_m.start()]
                + c1_swapped
                + txt[first_m.end() : second_m.start()]
                + c2_swapped
                + txt[second_m.end() :]
            )
            p.write_text(swapped_txt, encoding="utf-8")
            self._verify_both_modes_fail(repo, "exercise")

    @unittest.skipIf(IS_V2_REFACTOR, "1.x live-repo byte conservation lock superseded by v2_architecture")
    def test_adversarial_misassign_figure_across_chapters_or_tamper_png_fails(self) -> None:
        # 1. Misassign 1 ASR figure from 04_asr into 06_multistream in ZH + EN + book_manifest.json ("错分照片")
        with tempfile.TemporaryDirectory() as td:
            rels = [
                "chapters/04_asr-translation-speaker.md",
                "chapters_en/04_asr-translation-speaker.md",
                "chapters/06_multistream-omni-architectures.md",
                "chapters_en/06_multistream-omni-architectures.md",
                "scripts/book_manifest.json",
            ]
            repo = _make_overlay_repo(Path(td), rels)
            zh04 = (repo / rels[0]).read_text(encoding="utf-8")
            fm = re.search(r"!\[[^\]]*\]\((?:\.\./)?figures/(fig[^)\s]+\.png)\)", zh04)
            assert fm
            fig_name = fm.group(1)

            for src_rel, dst_rel, fdir in (
                (rels[0], rels[2], "figures"),
                (rels[1], rels[3], "figures_en"),
            ):
                src_txt = (repo / src_rel).read_text(encoding="utf-8")
                line_m = re.search(rf"!\[[^\]]*\]\((?:\.\./)?{fdir}/{re.escape(fig_name)}\)", src_txt)
                assert line_m
                (repo / src_rel).write_text(
                    src_txt[: line_m.start()] + src_txt[line_m.end() :],
                    encoding="utf-8",
                )
                (repo / dst_rel).write_text(
                    (repo / dst_rel).read_text(encoding="utf-8") + f"\n\n{line_m.group(0)}\n",
                    encoding="utf-8",
                )

            bm_path = repo / "scripts/book_manifest.json"
            bm = json.loads(bm_path.read_text(encoding="utf-8"))
            for item in bm["figures"]:
                if Path(item["file"]).name == fig_name:
                    item["chapter"] = "06_multistream-omni-architectures.md"
            bm_path.write_text(json.dumps(bm, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

            self._verify_both_modes_fail(repo, "misassigned")

        # 2. Mutate PNG bytes on disk
        with tempfile.TemporaryDirectory() as td:
            rel = "figures/fig00_omni_overview.png"
            repo = _make_overlay_repo(Path(td), [rel])
            p = repo / rel
            b = bytearray(p.read_bytes())
            b[-1] ^= 0xFF
            p.write_bytes(bytes(b))
            self._verify_both_modes_fail(repo, "PNG")

    @unittest.skipIf(IS_V2_REFACTOR, "1.x live-repo byte conservation lock superseded by v2_architecture")
    def test_adversarial_quant_report_todo_stub_wav_lockfile_and_evidence_mutations_fail(self) -> None:
        # 1. Corrupt 1 quantitative report JSON value
        qrel = self.batch2_snapshot["quant_reports"][0]["path"]
        with tempfile.TemporaryDirectory() as td:
            repo = _make_overlay_repo(Path(td), [qrel])
            qp = repo / qrel
            qobj = json.loads(qp.read_text(encoding="utf-8"))
            qobj["_tampered_metric"] = 12345
            qp.write_text(json.dumps(qobj, indent=2), encoding="utf-8")
            self._verify_both_modes_fail(repo, "Quantitative report")

        # 2. Replace StudentTodoError raise with syntactically valid `return None` in 1 student/stubs.py function
        srel = self.batch2_snapshot["student_stubs"]["files"][0]["path"]
        with tempfile.TemporaryDirectory() as td:
            repo = _make_overlay_repo(Path(td), [srel])
            sp = repo / srel
            lines = sp.read_text(encoding="utf-8").splitlines()
            tree = ast.parse("\n".join(lines), filename=str(sp))
            replaced = False
            for node in tree.body:
                if isinstance(node, ast.FunctionDef) and node.name.startswith("todo_"):
                    for sub in ast.walk(node):
                        if isinstance(sub, ast.Raise) and sub.end_lineno is not None:
                            indent = " " * sub.col_offset
                            lines[sub.lineno - 1 : sub.end_lineno] = [f"{indent}return None"]
                            replaced = True
                            break
                if replaced:
                    break
            self.assertTrue(replaced)
            sp.write_text("\n".join(lines) + "\n", encoding="utf-8")
            self._verify_both_modes_fail(repo, "StudentTodoError")

        # 3. Drop 1 recorded real_voice WAV from disk
        wrel = "assets/audio/real_voice/rv_001_20.wav"
        with tempfile.TemporaryDirectory() as td:
            repo = _make_overlay_repo(Path(td), [wrel])
            (repo / wrel).unlink()
            for base_obj, mode, deltas in (
                (self.batch5_snapshot, "baseline", None),
                (self.baseline_2996be9, "migration", self.batch5_deltas),
            ):
                errs = vpc.verify_conservation(
                    repo, base_obj, mode=mode, mapping_json=self.mapping, approved_deltas=deltas
                )
                self.assertTrue(errs, f"Dropping recorded WAV must fail in {mode}")

        # 4. Mutate 1 40-hex commit_sha in SOURCES.lock.json
        lrel = "codes/chapters/ch00/SOURCES.lock.json"
        with tempfile.TemporaryDirectory() as td:
            repo = _make_overlay_repo(Path(td), [lrel])
            lp = repo / lrel
            lobj = json.loads(lp.read_text(encoding="utf-8"))
            orig_sha = lobj["repositories"][0]["commit_sha"]
            lobj["repositories"][0]["commit_sha"] = ("0" if orig_sha[0] != "0" else "f") + orig_sha[1:]
            lp.write_text(json.dumps(lobj, indent=2), encoding="utf-8")
            self._verify_both_modes_fail(repo, "SOURCES.lock.json")

        # 5. Drop 1 evidence lock row from paper_readings.tsv
        prel = "reports/paper_readings.tsv"
        with tempfile.TemporaryDirectory() as td:
            repo = _make_overlay_repo(Path(td), [prel])
            pp = repo / prel
            lines = pp.read_text(encoding="utf-8").splitlines()
            pp.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
            self._verify_both_modes_fail(repo, "paper_readings")

    @unittest.skipIf(IS_V2_REFACTOR, "1.x live-repo byte conservation lock superseded by v2_architecture")
    def test_appledouble_sidecar_immunity_on_batch2_migration(self) -> None:
        """Verify macOS AppleDouble ._* sidecar files across chapters/figures/stubs never pollute extraction."""
        rels = [
            "chapters/04_asr-translation-speaker.md",
            "figures/fig00_omni_overview.png",
            "codes/chapters/ch00/student/stubs.py",
        ]
        with tempfile.TemporaryDirectory() as td:
            repo = _make_overlay_repo(Path(td), rels)
            (repo / "chapters/._04_asr-translation-speaker.md").write_bytes(b"\x00\x05\x16\x07appledouble")
            (repo / "figures/._fig999_phantom.png").write_bytes(b"\x00\x05\x16\x07appledouble")
            (repo / "codes/chapters/ch00/student/._stubs.py").write_bytes(b"\x00\x05\x16\x07appledouble")

            state = vpc.extract_repo_state(repo)
            self.assertEqual(
                vpc.verify_conservation(
                    repo, self.batch5_snapshot, mode="baseline", mapping_json=self.mapping, extracted_state=state
                ),
                [],
            )
            self.assertEqual(
                vpc.verify_conservation(
                    repo,
                    self.baseline_2996be9,
                    mode="migration",
                    mapping_json=self.mapping,
                    approved_deltas=self.batch5_deltas,
                    extracted_state=state,
                ),
                [],
            )

    def test_redteam_migration_pocs_fail_closed(self) -> None:
        """Verify Red-Team migration-mode PoCs fail closed under both resigned_baseline_anchor (Batch 5) and legacy deltas."""
        # 0. Missing mapping_json in migration mode must fail closed
        errs_nomap = vpc.verify_conservation(
            ROOT,
            self.baseline_2996be9,
            mode="migration",
            mapping_json=None,
            approved_deltas=self.batch5_deltas,
            extracted_state=self.clean_state,
        )
        self.assertTrue(any("requires a valid Option C chapter mapping JSON" in e for e in errs_nomap), errs_nomap)

        # 1. Injecting an extra untagged $$ display equation in migration mode must fail
        st_untagged = copy.deepcopy(self.clean_state)
        st_untagged["zh"]["untagged_display_hashes"].append("d" * 64)
        st_untagged["summary_counts"]["display_equations_untagged_zh"] += 1
        errs = vpc.verify_conservation(
            ROOT,
            self.baseline_2996be9,
            mode="migration",
            mapping_json=self.mapping,
            approved_deltas=self.batch5_deltas,
            extracted_state=st_untagged,
        )
        self.assertTrue(any("Untagged display equation multiset" in e for e in errs), errs)

        # 2. Bogus unrelated approved_deltas ID must fail closed
        bad_deltas = copy.deepcopy(self.batch5_deltas)
        bad_deltas["equations"] = list(bad_deltas.get("equations", [])) + ["DUMMY_UNRELATED_TAG"]
        errs = vpc.verify_conservation(
            ROOT,
            self.baseline_2996be9,
            mode="migration",
            mapping_json=self.mapping,
            approved_deltas=bad_deltas,
            extracted_state=self.clean_state,
        )
        self.assertTrue(any("unknown equation tag" in e for e in errs), errs)

        # 3. Student stubs.py file SHA tampering must fail in migration mode
        st_stub = copy.deepcopy(self.clean_state)
        st_stub["student_stubs"]["files"][0]["sha256"] = "0" * 64
        errs = vpc.verify_conservation(
            ROOT,
            self.baseline_2996be9,
            mode="migration",
            mapping_json=self.mapping,
            approved_deltas=self.batch5_deltas,
            extracted_state=st_stub,
        )
        self.assertTrue(any("Student stubs.py" in e for e in errs), errs)

        # 4. Moving an UNAPPROVED exercise OR an APPROVED exercise to an unauthorized chapter must fail
        for target_eid in ("e01-01", "e04-03"):
            st_ex = copy.deepcopy(self.clean_state)
            for lang in ("zh", "en"):
                for ex_item in st_ex[lang]["exercises"]:
                    if ex_item["id"] == target_eid:
                        ex_item["file"] = "20_clinical-neuro-and-scientific-acoustics.md"
                        if target_eid == "e01-01":
                            ex_item["id"] = "e19-99"
                            ex_item["heading_code"] = "E19-99"
            errs = vpc.verify_conservation(
                ROOT,
                self.baseline_2996be9,
                mode="migration",
                mapping_json=self.mapping,
                approved_deltas=self.batch5_deltas,
                extracted_state=st_ex,
            )
            self.assertTrue(
                any(("Exercise" in e) or ("unauthorized chapter" in e) for e in errs),
                (target_eid, errs),
            )
            # Also verify legacy fine-grained migration path flags unauthorized chapter explicitly
            st_ex_b3 = copy.deepcopy(self.batch3_snapshot)
            for lang in ("zh", "en"):
                for ex_item in st_ex_b3[lang]["exercises"]:
                    if ex_item["id"] == target_eid:
                        ex_item["file"] = "20_clinical-neuro-and-scientific-acoustics.md"
                        if target_eid == "e01-01":
                            ex_item["id"] = "e19-99"
                            ex_item["heading_code"] = "E19-99"
            errs_b3 = vpc.verify_conservation(
                ROOT,
                self.baseline_2996be9,
                mode="migration",
                mapping_json=self.mapping,
                approved_deltas=self.batch3_deltas,
                extracted_state=st_ex_b3,
            )
            self.assertTrue(any("unauthorized chapter" in e for e in errs_b3), (target_eid, errs_b3))

        # 5. Moving a paper_readings citation or claim_readings record to an unauthorized chapter must fail
        st_ev = copy.deepcopy(self.clean_state)
        st_ev["evidence_locks"]["paper_readings"][0]["zh"] = "chapters/20_clinical-neuro-and-scientific-acoustics.md:10"
        for cl_item in st_ev["evidence_locks"]["claim_readings"]:
            if cl_item["id"] == "whisper-training":
                cl_item["document"] = "ch19"
        errs = vpc.verify_conservation(
            ROOT,
            self.baseline_2996be9,
            mode="migration",
            mapping_json=self.mapping,
            approved_deltas=self.batch5_deltas,
            extracted_state=st_ev,
        )
        self.assertTrue(any("Evidence lock ledgers" in e for e in errs), errs)

        st_ev_b3 = copy.deepcopy(self.batch3_snapshot)
        st_ev_b3["evidence_locks"]["paper_readings"][0]["zh"] = "chapters/20_clinical-neuro-and-scientific-acoustics.md:10"
        for cl_item in st_ev_b3["evidence_locks"]["claim_readings"]:
            if cl_item["id"] == "whisper-training":
                cl_item["document"] = "ch19"
        errs_ev_b3 = vpc.verify_conservation(
            ROOT,
            self.baseline_2996be9,
            mode="migration",
            mapping_json=self.mapping,
            approved_deltas=self.batch3_deltas,
            extracted_state=st_ev_b3,
        )
        self.assertTrue(any("unauthorized file" in e for e in errs_ev_b3), errs_ev_b3)
        self.assertTrue(any("unauthorized document" in e for e in errs_ev_b3), errs_ev_b3)

        # 6. Corrupting claim_readings text_sha256 (even on moved whisper-training or aria-prefix) must fail
        st_claim = copy.deepcopy(self.clean_state)
        st_claim["evidence_locks"]["claim_readings"][0]["text_sha256"] = {"zh": "0" * 64, "en": "0" * 64}
        st_claim["evidence_locks"]["claim_readings"][0]["document"] = "deleted_doc_id"
        errs = vpc.verify_conservation(
            ROOT,
            self.baseline_2996be9,
            mode="migration",
            mapping_json=self.mapping,
            approved_deltas=self.batch5_deltas,
            extracted_state=st_claim,
        )
        self.assertTrue(any("Evidence lock ledgers" in e for e in errs), errs)
        self.assertTrue(any("unknown manifest document ID" in e for e in errs), errs)

    def test_redteam_resigned_baseline_anchor_tamper_fails_closed(self) -> None:
        """Adversarial tamper matrix for 2026-12-25 resigned_baseline_anchor cryptographic binding."""
        # 1. Tamper snapshot_file_sha256 -> must fail closed
        d_bad_fsha = copy.deepcopy(self.batch5_deltas)
        d_bad_fsha["resigned_baseline_anchor"]["snapshot_file_sha256"] = "0" * 64
        errs = vpc.verify_conservation(
            ROOT,
            self.baseline_2996be9,
            mode="migration",
            mapping_json=self.mapping,
            approved_deltas=d_bad_fsha,
            extracted_state=self.clean_state,
        )
        self.assertTrue(any("snapshot_file_sha256 tamper/mismatch" in e for e in errs), errs)

        # 2. Tamper snapshot_fingerprint_sha256 -> must fail closed
        d_bad_fp = copy.deepcopy(self.batch5_deltas)
        d_bad_fp["resigned_baseline_anchor"]["snapshot_fingerprint_sha256"] = "1" * 64
        errs = vpc.verify_conservation(
            ROOT,
            self.baseline_2996be9,
            mode="migration",
            mapping_json=self.mapping,
            approved_deltas=d_bad_fp,
            extracted_state=self.clean_state,
        )
        self.assertTrue(any("snapshot_fingerprint_sha256 tamper/mismatch" in e for e in errs), errs)

        # 3. Tamper source_baseline_fingerprint_sha256 -> must fail closed against 2996be9 anchor
        d_bad_src = copy.deepcopy(self.batch5_deltas)
        d_bad_src["resigned_baseline_anchor"]["source_baseline_fingerprint_sha256"] = "2" * 64
        errs = vpc.verify_conservation(
            ROOT,
            self.baseline_2996be9,
            mode="migration",
            mapping_json=self.mapping,
            approved_deltas=d_bad_src,
            extracted_state=self.clean_state,
        )
        self.assertTrue(any("source_baseline_fingerprint_sha256 does not match" in e for e in errs), errs)

        # 4. Directory traversal or missing file in snapshot_path -> must fail closed
        for bad_path in ("../outside.json", "reports/nonexistent_snapshot.json"):
            d_bad_path = copy.deepcopy(self.batch5_deltas)
            d_bad_path["resigned_baseline_anchor"]["snapshot_path"] = bad_path
            errs = vpc.verify_conservation(
                ROOT,
                self.baseline_2996be9,
                mode="migration",
                mapping_json=self.mapping,
                approved_deltas=d_bad_path,
                extracted_state=self.clean_state,
            )
            self.assertTrue(errs, f"Expected failure for snapshot_path={bad_path!r}")

        # 5. Tamper approved_structural_deltas (browser_labs_added / lockfile_repositories_added / summary_counts) -> fail closed
        d_bad_labs = copy.deepcopy(self.batch5_deltas)
        d_bad_labs["resigned_baseline_anchor"]["approved_structural_deltas"]["browser_labs_added"].pop()
        errs = vpc.verify_conservation(
            ROOT,
            self.baseline_2996be9,
            mode="migration",
            mapping_json=self.mapping,
            approved_deltas=d_bad_labs,
            extracted_state=self.clean_state,
        )
        self.assertTrue(any("browser_labs mismatch" in e for e in errs), errs)

        d_bad_repos = copy.deepcopy(self.batch5_deltas)
        d_bad_repos["resigned_baseline_anchor"]["approved_structural_deltas"]["lockfile_repositories_added"].pop()
        errs = vpc.verify_conservation(
            ROOT,
            self.baseline_2996be9,
            mode="migration",
            mapping_json=self.mapping,
            approved_deltas=d_bad_repos,
            extracted_state=self.clean_state,
        )
        self.assertTrue(any("lockfile_repositories mismatch" in e for e in errs), errs)

        d_bad_sc = copy.deepcopy(self.batch5_deltas)
        d_bad_sc["resigned_baseline_anchor"]["approved_structural_deltas"]["summary_counts"]["evidence_locks_total"] = 1069
        errs = vpc.verify_conservation(
            ROOT,
            self.baseline_2996be9,
            mode="migration",
            mapping_json=self.mapping,
            approved_deltas=d_bad_sc,
            extracted_state=self.clean_state,
        )
        self.assertTrue(any("summary_counts['evidence_locks_total'] mismatch" in e for e in errs), errs)

        # 6. Deleting or adding unknown keys inside resigned_baseline_anchor -> fail closed
        d_missing_k = copy.deepcopy(self.batch5_deltas)
        del d_missing_k["resigned_baseline_anchor"]["edition"]
        errs = vpc.verify_conservation(
            ROOT,
            self.baseline_2996be9,
            mode="migration",
            mapping_json=self.mapping,
            approved_deltas=d_missing_k,
            extracted_state=self.clean_state,
        )
        self.assertTrue(any("resigned_baseline_anchor keys mismatch" in e for e in errs), errs)

        # 7. Mutating on-disk reports/phase2_conservation_batch5.json by 1 byte -> fail closed
        snap_rel = "reports/phase2_conservation_batch5.json"
        with tempfile.TemporaryDirectory() as td:
            repo = _make_overlay_repo(Path(td), [snap_rel])
            sp = repo / snap_rel
            sp.write_bytes(sp.read_bytes() + b"\n")
            errs = vpc.verify_conservation(
                repo,
                self.baseline_2996be9,
                mode="migration",
                mapping_json=self.mapping,
                approved_deltas=self.batch5_deltas,
                extracted_state=self.clean_state,
            )
            self.assertTrue(any("snapshot_file_sha256 tamper/mismatch" in e for e in errs), errs)

    def test_overlay_repo_windows_symlink_fallback(self) -> None:
        """Verify _make_overlay_repo falls back to safe copy when os.symlink raises WinError 1314."""
        snap_rel = "reports/phase2_conservation_batch5.json"
        with (
            mock.patch.object(
                os,
                "symlink",
                side_effect=OSError(1314, "A required privilege is not held by the client"),
            ),
            tempfile.TemporaryDirectory() as td,
        ):
            repo = _make_overlay_repo(Path(td), [snap_rel])
            self.assertFalse((repo / "dist").exists())
            self.assertFalse((repo / "site").exists())
            self.assertFalse((repo / ".git").exists())
            sp = repo / snap_rel
            self.assertTrue(sp.is_file() and not sp.is_symlink())
            sp.write_bytes(sp.read_bytes() + b"\n")
            errs = vpc.verify_conservation(
                repo,
                self.baseline_2996be9,
                mode="migration",
                mapping_json=self.mapping,
                approved_deltas=self.batch5_deltas,
                extracted_state=self.clean_state,
            )
            self.assertTrue(any("snapshot_file_sha256 tamper/mismatch" in e for e in errs), errs)

    def test_redteam_migration_equation_swap_and_scoped_delta_rejections(self) -> None:
        """RT-B1..B6: Tagged equation swap, scoped equation/untagged bypasses, and lock tampering must fail."""
        # RT-B1: Swapping two tagged display equations' invariant_math_sha256 must fail under both Batch 5 anchor & legacy migration
        st_swap = copy.deepcopy(self.clean_state)
        eq0 = st_swap["zh"]["tagged_display_equations"][0]
        eq1 = st_swap["zh"]["tagged_display_equations"][1]
        eq0["invariant_math_sha256"], eq1["invariant_math_sha256"] = (
            eq1["invariant_math_sha256"],
            eq0["invariant_math_sha256"],
        )
        errs = vpc.verify_conservation(
            ROOT,
            self.baseline_2996be9,
            mode="migration",
            mapping_json=self.mapping,
            approved_deltas=self.batch5_deltas,
            extracted_state=st_swap,
        )
        self.assertTrue(any("tagged equation latex" in e.lower() for e in errs), errs)

        # RT-B2: Approving tag eq[0] (with valid lock) while mutating eq[10] must fail migration mode
        st_eq_scope = copy.deepcopy(self.batch3_snapshot)
        deltas_eq = copy.deepcopy(self.batch3_deltas)
        eq0_zh = st_eq_scope["zh"]["tagged_display_equations"][0]
        eq0_en = next(e for e in st_eq_scope["en"]["tagged_display_equations"] if e["tag"] == eq0_zh["tag"])
        deltas_eq["equations"] = [eq0_zh["tag"]]
        deltas_eq["equation_locks"] = {
            eq0_zh["tag"]: {
                "file": eq0_zh["file"],
                "zh_invariant_math_sha256": eq0_zh["invariant_math_sha256"],
                "en_invariant_math_sha256": eq0_en["invariant_math_sha256"],
                "reason": "RT-B2 scoped approval test",
            }
        }
        st_eq_scope["zh"]["tagged_display_equations"][10]["invariant_math_sha256"] = "b" * 64
        errs = vpc.verify_conservation(
            ROOT,
            self.baseline_2996be9,
            mode="migration",
            mapping_json=self.mapping,
            approved_deltas=deltas_eq,
            extracted_state=st_eq_scope,
        )
        self.assertTrue(any("tagged equation LaTeX" in e for e in errs), errs)

        # RT-B2b: Mutating an ALREADY APPROVED equation in equation_locks OR a live Batch 5 equation by 1 symbol MUST fail closed
        st_locked_eq_b3 = copy.deepcopy(self.batch3_snapshot)
        st_locked_eq_b3["zh"]["tagged_display_equations"][0]["invariant_math_sha256"] = "a" * 64
        errs_lk = vpc.verify_conservation(
            ROOT,
            self.baseline_2996be9,
            mode="migration",
            mapping_json=self.mapping,
            approved_deltas=deltas_eq,
            extracted_state=st_locked_eq_b3,
        )
        self.assertTrue(any("pinned equation_locks" in e for e in errs_lk), errs_lk)

        st_locked_eq_b5 = copy.deepcopy(self.clean_state)
        st_locked_eq_b5["zh"]["tagged_display_equations"][0]["invariant_math_sha256"] = "a" * 64
        errs_lk5 = vpc.verify_conservation(
            ROOT,
            self.baseline_2996be9,
            mode="migration",
            mapping_json=self.mapping,
            approved_deltas=self.batch5_deltas,
            extracted_state=st_locked_eq_b5,
        )
        self.assertTrue(any("Tagged equation LaTeX" in e for e in errs_lk5), errs_lk5)

        # RT-B3: Approving untagged[0] while mutating untagged[5] must fail migration mode
        st_un_scope = copy.deepcopy(self.batch3_snapshot)
        deltas_un = copy.deepcopy(self.batch3_deltas)
        deltas_un["untagged_equations"] = [self.baseline_2996be9["zh"]["untagged_display_hashes"][0]]
        deltas_un["added_untagged_equations"] = []
        target_h = self.baseline_2996be9["zh"]["untagged_display_hashes"][5]
        idx_h = st_un_scope["zh"]["untagged_display_hashes"].index(target_h)
        st_un_scope["zh"]["untagged_display_hashes"][idx_h] = "c" * 64
        errs = vpc.verify_conservation(
            ROOT,
            self.baseline_2996be9,
            mode="migration",
            mapping_json=self.mapping,
            approved_deltas=deltas_un,
            extracted_state=st_un_scope,
        )
        self.assertTrue(any("unapproved hash mutation" in e for e in errs), errs)

        # RT-B6: Tampering with paper_readings reading_sha256 must fail closed under Batch 5 anchor AND legacy added_paper_locks
        st_added_pr = copy.deepcopy(self.clean_state)
        st_added_pr["evidence_locks"]["paper_readings"][-1]["reading_sha256"] = "e" * 64
        errs_ap = vpc.verify_conservation(
            ROOT,
            self.baseline_2996be9,
            mode="migration",
            mapping_json=self.mapping,
            approved_deltas=self.batch5_deltas,
            extracted_state=st_added_pr,
        )
        self.assertTrue(any("Evidence lock ledgers" in e for e in errs_ap), errs_ap)

    def test_redteam_paper_and_claim_lock_origin_and_seal_rejections(self) -> None:
        """RT-B4..B5: Forged paper_readings extracted_state seals, duplicate indices, and forged old_zh/old_document fail."""
        # RT-B4: Mutating paper_readings[0] line to :1 and reading_sha256 to d*64 fails closed under Batch 5 anchor & legacy migration
        st_pr = copy.deepcopy(self.clean_state)
        st_pr["evidence_locks"]["paper_readings"][0]["zh"] = "chapters/04_asr-translation-speaker.md:1"
        st_pr["evidence_locks"]["paper_readings"][0]["reading_sha256"] = "d" * 64
        errs = vpc.verify_conservation(
            ROOT,
            self.baseline_2996be9,
            mode="migration",
            mapping_json=self.mapping,
            approved_deltas=self.batch5_deltas,
            extracted_state=st_pr,
        )
        self.assertTrue(any("Evidence lock ledgers" in e for e in errs), errs)

        st_pr_b3 = copy.deepcopy(self.batch3_snapshot)
        st_pr_b3["evidence_locks"]["paper_readings"][0]["zh"] = "chapters/04_asr-translation-speaker.md:1"
        st_pr_b3["evidence_locks"]["paper_readings"][0]["reading_sha256"] = "d" * 64
        errs_b3 = vpc.verify_conservation(
            ROOT,
            self.baseline_2996be9,
            mode="migration",
            mapping_json=self.mapping,
            approved_deltas=self.batch3_deltas,
            extracted_state=st_pr_b3,
        )
        self.assertTrue(
            any(("missing citation" in e) or ("cryptographic reading_sha256 mismatch" in e) or ("paper_readings.tsv" in e) for e in errs_b3),
            errs_b3,
        )

        # RT-B5a: Forged old_zh and duplicate index in paper_locks must fail
        deltas_bad_pl = copy.deepcopy(self.batch3_deltas)
        deltas_bad_pl["paper_locks"][0]["old_zh"] = "chapters/FAKE_FILE.md:999"
        deltas_bad_pl["paper_locks"].append(copy.deepcopy(self.batch3_deltas["paper_locks"][1]))
        errs = vpc.verify_conservation(
            ROOT,
            self.baseline_2996be9,
            mode="migration",
            mapping_json=self.mapping,
            approved_deltas=deltas_bad_pl,
            extracted_state=self.batch3_snapshot,
        )
        self.assertTrue(any("old_zh/old_en" in e for e in errs), errs)
        self.assertTrue(any("Duplicate index" in e for e in errs), errs)

        # RT-B5b: Forged old_document or inconsistent claims vs claim_locks must fail
        deltas_bad_cl = copy.deepcopy(self.batch3_deltas)
        deltas_bad_cl["claim_locks"]["aria-prefix"]["old_document"] = "ch99"
        deltas_bad_cl["claims"] = []
        errs = vpc.verify_conservation(
            ROOT,
            self.baseline_2996be9,
            mode="migration",
            mapping_json=self.mapping,
            approved_deltas=deltas_bad_cl,
            extracted_state=self.batch3_snapshot,
        )
        self.assertTrue(any("old_document" in e for e in errs), errs)
        self.assertTrue(any("text_sha256_changed=true" in e for e in errs), errs)

    def test_redteam_mandatory_lock_pairing_and_wave5_regressions(self) -> None:
        """RT-B7 & Wave 5 Red-Team regressions: mandatory *_locks pairing, anchor deletion, LaTeX braces, Lab HTMLs, HB-04."""
        # 1a. Deleting resigned_baseline_anchor from Batch 5 deltas MUST fail closed (no silent waiver)
        tampered_b5 = copy.deepcopy(self.batch5_deltas)
        del tampered_b5["resigned_baseline_anchor"]
        errs_no_anchor = vpc.verify_conservation(
            ROOT,
            self.baseline_2996be9,
            mode="migration",
            mapping_json=self.mapping,
            approved_deltas=tampered_b5,
            extracted_state=self.clean_state,
        )
        self.assertTrue(errs_no_anchor, "Deleting resigned_baseline_anchor must fail closed")

        # 1b. Deleting any mandatory *_locks dict while its companion list is non-empty MUST fail closed!
        full_lock_probe = copy.deepcopy(self.batch3_deltas)
        full_lock_probe["equations"] = [self.batch3_snapshot["zh"]["tagged_display_equations"][0]["tag"]]
        full_lock_probe["equation_locks"] = {
            full_lock_probe["equations"][0]: {
                "file": self.batch3_snapshot["zh"]["tagged_display_equations"][0]["file"],
                "zh_invariant_math_sha256": self.batch3_snapshot["zh"]["tagged_display_equations"][0]["invariant_math_sha256"],
                "en_invariant_math_sha256": self.batch3_snapshot["en"]["tagged_display_equations"][0]["invariant_math_sha256"],
                "reason": "probe",
            }
        }
        full_lock_probe["untagged_equations"] = [self.baseline_2996be9["zh"]["untagged_display_hashes"][0]]
        full_lock_probe["added_untagged_equations"] = []
        sample_fig = self.baseline_2996be9["figures"][0]
        sample_qrep = self.baseline_2996be9["quant_reports"][0]
        full_lock_probe["figures"] = [sample_fig["filename"], sample_qrep["path"]]
        full_lock_probe["figure_locks"] = {
            sample_fig["filename"]: {"zh_sha256": sample_fig["zh_sha256"], "en_sha256": sample_fig["en_sha256"]}
        }
        full_lock_probe["quant_report_locks"] = {sample_qrep["path"]: sample_qrep["canonical_sha256"]}
        sample_stub = self.baseline_2996be9["student_stubs"]["files"][0]
        full_lock_probe["student_stubs"] = [sample_stub["path"]]
        full_lock_probe["student_stub_locks"] = {sample_stub["path"]: sample_stub["sha256"]}
        sample_wav = self.baseline_2996be9["audio"]["files"][0]
        full_lock_probe["audio"] = [sample_wav["path"]]
        full_lock_probe["audio_locks"] = {sample_wav["path"]: sample_wav["sha256"]}
        sample_pr = self.batch3_snapshot["evidence_locks"]["paper_readings"][0]
        full_lock_probe["added_paper_readings"] = [sample_pr["reference"]]
        full_lock_probe["added_paper_locks"] = [
            {
                "index": 0,
                "reference": sample_pr["reference"],
                "zh": sample_pr["zh"],
                "en": sample_pr["en"],
                "reading_sha256": sample_pr["reading_sha256"],
                "reason": "probe",
            }
        ]
        self.assertEqual(vpc._validate_approved_deltas(full_lock_probe, self.baseline_2996be9, self.batch3_snapshot), [])

        for lock_key, expected_err in (
            ("equation_locks", "equation_locks"),
            ("added_untagged_equations", "added_untagged_equations"),
            ("figure_locks", "figure_locks or quant_report_locks"),
            ("quant_report_locks", "figure_locks or quant_report_locks"),
            ("student_stub_locks", "student_stub_locks"),
            ("audio_locks", "audio_locks"),
            ("exercise_locks", "exercise_locks"),
            ("claim_locks", "claim_locks"),
            ("paper_locks", "paper_locks"),
            ("added_paper_locks", "added_paper_locks"),
            ("catalog_locks", "catalog_locks"),
        ):
            tampered_d = copy.deepcopy(full_lock_probe)
            del tampered_d[lock_key]
            errs = vpc._validate_approved_deltas(tampered_d, self.baseline_2996be9, self.batch3_snapshot)
            self.assertTrue(
                any(expected_err in e for e in errs),
                f"Deleting {lock_key!r} must fail closed with {expected_err!r}, got {errs}",
            )

        # 2. Injecting an unlocked figure ID (e.g. 'fig00') into approved_deltas['figures'] must fail closed
        tampered_fig_id = copy.deepcopy(self.batch5_deltas)
        tampered_fig_id["figures"] = list(tampered_fig_id.get("figures", [])) + ["fig00"]
        errs_fid = vpc.verify_conservation(
            ROOT,
            self.baseline_2996be9,
            mode="migration",
            mapping_json=self.mapping,
            approved_deltas=tampered_fig_id,
            extracted_state=self.clean_state,
        )
        self.assertTrue(any("figure_locks or quant_report_locks" in e for e in errs_fid), errs_fid)

        # 3. Wave 5 content/operability regressions across bilingual chapters, handbooks, labs, and figure scripts
        if not IS_V2_REFACTOR:
            dbl_sub_sup_re = re.compile(r"[_^]\\[A-Za-z]+_")
            lab_link_re = re.compile(r"assets/readme/lab/(lab[0-9a-z_]+\.html)")
            actual_labs = {p.name for p in (ROOT / "assets/readme/lab").glob("*.html")}
            for doc_dir in (
                "chapters",
                "chapters_en",
                "codes/chapters/ch00/research",
                "codes/chapters/ch00/research_en",
                "docs",
            ):
                for md_p in sorted((ROOT / doc_dir).glob("*.md")):
                    txt = md_p.read_text(encoding="utf-8")
                    self.assertIsNone(
                        dbl_sub_sup_re.search(txt),
                        f"Unbraced LaTeX double subscript/superscript in {md_p.relative_to(ROOT)}",
                    )
                    for lm in lab_link_re.finditer(txt):
                        self.assertIn(
                            lm.group(1),
                            actual_labs,
                            f"Broken browser lab link {lm.group(1)!r} in {md_p.relative_to(ROOT)}",
                        )

            for hb_rel in (
                "codes/chapters/ch00/research/04_serving_edge_and_voice_agents.md",
                "codes/chapters/ch00/research_en/04_serving_edge_and_voice_agents.md",
                "codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md",
                "codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md",
            ):
                hb_txt = (ROOT / hb_rel).read_text(encoding="utf-8")
                self.assertIn("LocalSmartTurnAnalyzerV3", hb_txt)
                self.assertIn("local-smart-turn", hb_txt, f"Missing local-smart-turn extra in {hb_rel}")

            for ch19_rel, exp_ref in (
                ("chapters/19_embodied-av-avatars-gui-agents.md", "式 (19-4) ～ 式 (19-11)"),
                ("chapters_en/19_embodied-av-avatars-gui-agents.md", "Eqs. (19-4)–(19-11)"),
            ):
                ch19_txt = (ROOT / ch19_rel).read_text(encoding="utf-8")
                self.assertIn(r"\tag{19-4}", ch19_txt)
                self.assertIn(exp_ref, ch19_txt)
                self.assertNotIn("Eqs. 8-12, 18-4", ch19_txt)

            ov_zh = (ROOT / "chapters/00_overview.md").read_text(encoding="utf-8")
            self.assertIn("高阶数学与四大专题", ov_zh)
            self.assertNotIn("高阶数学与五大专题", ov_zh)

            mq2_txt = (ROOT / "scripts/make_quant_part2.py").read_text(encoding="utf-8")
            self.assertNotIn("E16-09", mq2_txt)
            self.assertNotIn("附录 C §22.", mq2_txt)
            self.assertNotIn("§22.1.5", mq2_txt)

    def test_run_portable_ci_wires_final_batch5_conservation_ledgers(self) -> None:
        """Verify 1.x Batch 5 conservation ledgers remain archived and gated off under v2_architecture."""
        from unittest import mock
        from scripts import run_portable_ci

        ci_src = (ROOT / "scripts/run_portable_ci.py").read_text(encoding="utf-8")
        self.assertNotIn("phase2_batch3_approved_deltas.json", ci_src)
        self.assertNotIn("phase2_conservation_batch3.json", ci_src)
        self.assertIn("reports/phase2_batch5_approved_deltas.json", ci_src)
        self.assertIn("reports/phase2_conservation_batch5.json", ci_src)

        # Under active v2_architecture, legacy 1.x verify_phase2_conservation is skipped
        recorded_v2: list[tuple[str, list[str]]] = []
        with (
            mock.patch.object(run_portable_ci, "run_step", side_effect=lambda lbl, cmd: recorded_v2.append((lbl, list(cmd)))),
            mock.patch.object(run_portable_ci, "run_lockfile_verify", return_value=None),
        ):
            rc_v2 = run_portable_ci.main(["--profile", "full-release"])
        self.assertEqual(rc_v2, 0)
        v2_conservation_cmds = [cmd for _lbl, cmd in recorded_v2 if "scripts/verify_phase2_conservation.py" in cmd]
        if IS_V2_REFACTOR or IS_V3_ACTIVE:
            self.assertEqual(v2_conservation_cmds, [])

        # When v2_architecture and v3_architecture are absent (legacy 1.x manifest), full-release still wires exact Batch 5 ledgers
        legacy_manifest = copy.deepcopy(_load_manifest(ROOT))
        legacy_manifest.pop("v2_architecture", None)
        legacy_manifest.pop("v3_architecture", None)
        recorded_legacy: list[tuple[str, list[str]]] = []
        with (
            mock.patch.object(run_portable_ci, "load_manifest", return_value=legacy_manifest),
            mock.patch.object(run_portable_ci, "run_step", side_effect=lambda lbl, cmd: recorded_legacy.append((lbl, list(cmd)))),
            mock.patch.object(run_portable_ci, "run_lockfile_verify", return_value=None),
        ):
            rc = run_portable_ci.main(["--profile", "full-release"])
        self.assertEqual(rc, 0)

        conservation_cmds = [cmd for _lbl, cmd in recorded_legacy if "scripts/verify_phase2_conservation.py" in cmd]
        self.assertEqual(len(conservation_cmds), 2, conservation_cmds)
        mig_cmd, base_cmd = conservation_cmds
        self.assertIn("migration", mig_cmd)
        self.assertIn("reports/phase2_conservation_baseline_2996be9.json", mig_cmd)
        self.assertIn("reports/phase2_batch5_approved_deltas.json", mig_cmd)
        self.assertIn("baseline", base_cmd)
        self.assertIn("reports/phase2_conservation_batch5.json", base_cmd)
        computed_fp = vpc.compute_payload_fingerprint(self.batch5_snapshot)
        anchor = self.batch5_deltas["resigned_baseline_anchor"]
        self.assertEqual(self.batch5_snapshot["fingerprint_sha256"], computed_fp)
        self.assertEqual(anchor["snapshot_fingerprint_sha256"], computed_fp)
        self.assertEqual(
            anchor["snapshot_file_sha256"],
            hashlib.sha256(BATCH5_SNAPSHOT_PATH.read_bytes()).hexdigest(),
        )
        self.assertEqual(
            anchor["source_baseline_fingerprint_sha256"],
            self.baseline_2996be9["fingerprint_sha256"],
        )


if __name__ == "__main__":
    unittest.main()
