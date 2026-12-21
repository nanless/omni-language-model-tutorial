"""Adversarial unit tests for Phase 2 conservation baseline and verifier."""
from __future__ import annotations

import ast
import copy
import json
import os
from pathlib import Path
import re
import tempfile
import unittest

from scripts import verify_phase2_conservation as vpc

ROOT = Path(__file__).resolve().parents[1]
BASELINE_PATH = ROOT / "reports/phase2_conservation_baseline_2996be9.json"
MAPPING_PATH = ROOT / "reports/carbon_phase2_chapter_mapping_2026-12-21.json"


def _make_overlay_repo(tmp_dir: Path, mutable_rel_paths: list[str]) -> Path:
    """Create a fast zero-copy symlink overlay of ROOT with writable copies of ``mutable_rel_paths``."""
    mutable_set = {Path(p).as_posix() for p in mutable_rel_paths}
    mutable_ancestors: set[str] = set()
    for rel in mutable_set:
        parts = Path(rel).parts
        for k in range(1, len(parts)):
            mutable_ancestors.add(Path(*parts[:k]).as_posix())

    def _populate(src_dir: Path, dst_dir: Path, rel_prefix: str) -> None:
        dst_dir.mkdir(parents=True, exist_ok=True)
        for entry in src_dir.iterdir():
            if entry.name in (".git", "__pycache__") or entry.name.startswith("._"):
                continue
            rel = f"{rel_prefix}/{entry.name}" if rel_prefix else entry.name
            dst_entry = dst_dir / entry.name
            if rel in mutable_set and entry.is_file():
                dst_entry.write_bytes(entry.read_bytes())
            elif rel in mutable_ancestors and entry.is_dir():
                _populate(entry, dst_entry, rel)
            else:
                os.symlink(entry, dst_entry)

    overlay = tmp_dir / "repo"
    _populate(ROOT, overlay, "")
    return overlay


class TestPhase2Conservation(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
        cls.mapping = json.loads(MAPPING_PATH.read_text(encoding="utf-8"))
        cls.clean_state = vpc.extract_repo_state(ROOT)

    def _verify_both_modes_fail(self, repo: Path, expected_substring: str | None = None) -> None:
        state = vpc.extract_repo_state(repo)
        for mode in ("baseline", "migration"):
            errs = vpc.verify_conservation(
                repo,
                self.baseline,
                mode=mode,
                mapping_json=self.mapping,
                extracted_state=state,
            )
            self.assertTrue(errs, f"Expected failure in mode={mode}, got PASS")
            if expected_substring is not None:
                self.assertTrue(
                    any(expected_substring in e for e in errs),
                    f"Expected {expected_substring!r} in mode={mode} errors, got {errs}",
                )

    def test_baseline_fingerprint_integrity_counts_and_zero_drift(self) -> None:
        self.assertTrue(BASELINE_PATH.is_file())
        self.assertEqual(
            self.baseline["fingerprint_sha256"],
            vpc.compute_payload_fingerprint(self.baseline),
        )
        sc = self.baseline["summary_counts"]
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

        self.assertEqual(
            vpc.verify_conservation(
                ROOT, self.baseline, mode="baseline", mapping_json=self.mapping, extracted_state=self.clean_state
            ),
            [],
        )
        self.assertEqual(
            vpc.verify_conservation(
                ROOT, self.baseline, mode="migration", mapping_json=self.mapping, extracted_state=self.clean_state
            ),
            [],
        )

        # Hand-editing a count in baseline JSON without regenerating fingerprint_sha256 must fail closed
        tampered = copy.deepcopy(self.baseline)
        tampered["summary_counts"]["exercises_zh"] = 337
        errs = vpc.verify_conservation(
            ROOT, tampered, mode="baseline", mapping_json=self.mapping, extracted_state=self.clean_state
        )
        self.assertTrue(any("fingerprint_sha256 tamper/mismatch" in e for e in errs), errs)

    def test_adversarial_drop_numeric_or_symbolic_or_duplicate_equation_tag_fails(self) -> None:
        # 1. Drop 1 numeric tag (\tag{4-27a}) in ZH
        with tempfile.TemporaryDirectory() as td:
            rel = "chapters/04_multistream-omni-architectures.md"
            repo = _make_overlay_repo(Path(td), [rel])
            p = repo / rel
            txt = p.read_text(encoding="utf-8")
            self.assertIn(r"\tag{4-27a}", txt)
            p.write_text(txt.replace(r"\tag{4-27a}", "", 1), encoding="utf-8")
            self._verify_both_modes_fail(repo, "equation_tags")

        # 2. Drop 1 symbolic tag (`\tag{c-k}`) in Appendix A
        with tempfile.TemporaryDirectory() as td:
            rels = ["chapters/20_appendix-symbols-math.md", "chapters_en/20_appendix-symbols-math.md"]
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

    def test_adversarial_mutate_equation_rhs_keeping_549_tags_or_drop_untagged_math_fails(self) -> None:
        # 1. Mutate 1 equation RHS while keeping \tag{1-1} intact (549 tags still present!)
        with tempfile.TemporaryDirectory() as td:
            rel = "chapters/01_problem-definition.md"
            repo = _make_overlay_repo(Path(td), [rel])
            p = repo / rel
            txt = p.read_text(encoding="utf-8")
            mutated = re.sub(r"(\\tag\{1-1\})", r"+ 999999 \1", txt, count=1)
            self.assertNotEqual(txt, mutated)
            p.write_text(mutated, encoding="utf-8")
            self._verify_both_modes_fail(repo, "equation LaTeX")

        # 2. Drop 1 untagged display $$...$$ block in Appendix A
        with tempfile.TemporaryDirectory() as td:
            rel = "chapters/20_appendix-symbols-math.md"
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

    def test_adversarial_drop_or_replace_exercise_text_or_swap_answers_fails(self) -> None:
        rel = "chapters/05_asr-translation-speaker.md"

        # 1. Drop 1 exercise anchor (<a id="e05-01"></a>)
        with tempfile.TemporaryDirectory() as td:
            repo = _make_overlay_repo(Path(td), [rel])
            p = repo / rel
            txt = p.read_text(encoding="utf-8")
            self.assertIn('<a id="e05-01"></a>', txt)
            p.write_text(txt.replace('<a id="e05-01"></a>', "", 1), encoding="utf-8")
            self._verify_both_modes_fail(repo, "Exercise")

        # 2. Replace 1 exercise stem prose while keeping <a id="e05-01"></a>, #### E05-01, and 3 <details> drawers
        with tempfile.TemporaryDirectory() as td:
            repo = _make_overlay_repo(Path(td), [rel])
            p = repo / rel
            txt = p.read_text(encoding="utf-8")
            mutated = re.sub(
                r"(####\s+E05-01[^\n]*\n+)(.+?)(\n+<details\b)",
                r"\1本题题干已被恶意替换为另一道完全无关的伪造问题。\3",
                txt,
                count=1,
                flags=re.S,
            )
            self.assertNotEqual(txt, mutated)
            p.write_text(mutated, encoding="utf-8")
            self._verify_both_modes_fail(repo, "Exercise")

        # 3. Swap final-answer <details> drawers between E05-01 and E05-02 (individual multisets stay identical!)
        with tempfile.TemporaryDirectory() as td:
            repo = _make_overlay_repo(Path(td), [rel])
            p = repo / rel
            txt = p.read_text(encoding="utf-8")
            m1 = re.search(r'<a id="e05-01"></a>.*?(?=<a id="e05-02"></a>)', txt, flags=re.S)
            m2 = re.search(r'<a id="e05-02"></a>.*?(?=<a id="e05-03"></a>)', txt, flags=re.S)
            assert m1 and m2
            d1 = list(re.finditer(r"<details\b[^>]*>.*?</details>", m1.group(0), flags=re.S))
            d2 = list(re.finditer(r"<details\b[^>]*>.*?</details>", m2.group(0), flags=re.S))
            ans1 = d1[-1].group(0)
            ans2 = d2[-1].group(0)
            self.assertNotEqual(ans1, ans2)
            c1_swapped = m1.group(0)[: d1[-1].start()] + ans2 + m1.group(0)[d1[-1].end() :]
            c2_swapped = m2.group(0)[: d2[-1].start()] + ans1 + m2.group(0)[d2[-1].end() :]
            swapped_txt = txt[: m1.start()] + c1_swapped + c2_swapped + txt[m2.end() :]
            p.write_text(swapped_txt, encoding="utf-8")
            self._verify_both_modes_fail(repo, "Exercise")

    def test_adversarial_misassign_figure_across_chapters_or_tamper_png_fails(self) -> None:
        # 1. Misassign 1 ASR figure from 05_asr into 04_multistream in ZH + EN + book_manifest.json ("错分照片")
        with tempfile.TemporaryDirectory() as td:
            rels = [
                "chapters/05_asr-translation-speaker.md",
                "chapters_en/05_asr-translation-speaker.md",
                "chapters/04_multistream-omni-architectures.md",
                "chapters_en/04_multistream-omni-architectures.md",
                "scripts/book_manifest.json",
            ]
            repo = _make_overlay_repo(Path(td), rels)
            zh05 = (repo / rels[0]).read_text(encoding="utf-8")
            fm = re.search(r"!\[[^\]]*\]\((?:\.\./)?figures/(fig[^)\s]+\.png)\)", zh05)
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
                    item["chapter"] = "04_multistream-omni-architectures.md"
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

    def test_adversarial_quant_report_todo_stub_wav_lockfile_and_evidence_mutations_fail(self) -> None:
        # 1. Corrupt 1 quantitative report JSON value
        qrel = self.baseline["quant_reports"][0]["path"]
        with tempfile.TemporaryDirectory() as td:
            repo = _make_overlay_repo(Path(td), [qrel])
            qp = repo / qrel
            qobj = json.loads(qp.read_text(encoding="utf-8"))
            qobj["_tampered_metric"] = 12345
            qp.write_text(json.dumps(qobj, indent=2), encoding="utf-8")
            self._verify_both_modes_fail(repo, "Quantitative report")

        # 2. Replace StudentTodoError raise with syntactically valid `return None` in 1 student/stubs.py function
        srel = self.baseline["student_stubs"]["files"][0]["path"]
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
            for mode in ("baseline", "migration"):
                errs = vpc.verify_conservation(repo, self.baseline, mode=mode, mapping_json=self.mapping)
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

    def test_migration_mode_accepts_valid_3chapter_reorder_renumber_and_ignores_appledouble(self) -> None:
        """Simulate Batch 2 Option C 05->04, 06->05, 04->06 chapter/equation/exercise renumber + AppleDouble noise."""
        rels = [
            "chapters/04_multistream-omni-architectures.md",
            "chapters/05_asr-translation-speaker.md",
            "chapters/06_tts-speech-generation.md",
            "chapters_en/04_multistream-omni-architectures.md",
            "chapters_en/05_asr-translation-speaker.md",
            "chapters_en/06_tts-speech-generation.md",
            "scripts/book_manifest.json",
            "reports/paper_readings.tsv",
            "figures/fig00_omni_overview.png",
            "codes/chapters/ch00/student/stubs.py",
        ]
        perm = [
            ("05_asr-translation-speaker.md", "04_asr-translation-speaker.md", "5", "4", "05", "04"),
            ("06_tts-speech-generation.md", "05_tts-speech-generation.md", "6", "5", "06", "05"),
            ("04_multistream-omni-architectures.md", "06_multistream-omni-architectures.md", "4", "6", "04", "06"),
        ]
        with tempfile.TemporaryDirectory() as td:
            repo = _make_overlay_repo(Path(td), rels)
            (repo / "chapters/._04_asr-translation-speaker.md").write_bytes(b"\x00\x05\x16\x07appledouble")
            (repo / "figures/._fig999_phantom.png").write_bytes(b"\x00\x05\x16\x07appledouble")
            (repo / "codes/chapters/ch00/student/._stubs.py").write_bytes(b"\x00\x05\x16\x07appledouble")

            for cdir in ("chapters", "chapters_en"):
                staged: dict[str, str] = {}
                for old_fn, new_fn, old_c, new_c, old_2d, new_2d in perm:
                    src_p = repo / cdir / old_fn
                    txt = src_p.read_text(encoding="utf-8")
                    src_p.unlink()
                    txt = re.sub(rf"\\tag\{{{old_c}-(\d+[a-z]?)\}}", rf"\\tag{{{new_c}-\1}}", txt)
                    txt = re.sub(rf'<a(\s+id=")e{old_2d}-(\d{{2}})("[^>]*></a>)', rf"<a\1e{new_2d}-\2\3", txt)
                    txt = re.sub(rf"(#{{3,4}}\s+)E{old_2d}-(\d{{2}})\b", rf"\1E{new_2d}-\2", txt)
                    staged[new_fn] = txt
                for new_fn, txt in staged.items():
                    (repo / cdir / new_fn).write_text(txt, encoding="utf-8")

            bm_path = repo / "scripts/book_manifest.json"
            bm = json.loads(bm_path.read_text(encoding="utf-8"))
            file_map = {old_fn: new_fn for old_fn, new_fn, *_ in perm}
            for ch in bm["chapters"]:
                if ch["file"] in file_map:
                    ch["file"] = file_map[ch["file"]]
            for fig in bm["figures"]:
                if fig["chapter"] in file_map:
                    fig["chapter"] = file_map[fig["chapter"]]
            bm_path.write_text(json.dumps(bm, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            pr_path = repo / "reports/paper_readings.tsv"
            pr_txt = pr_path.read_text(encoding="utf-8")
            temp_tokens = {old_fn: f"__TMP_{idx}__" for idx, (old_fn, *_rest) in enumerate(perm)}
            for old_fn, tok in temp_tokens.items():
                pr_txt = pr_txt.replace(old_fn, tok)
            for old_fn, new_fn, *_rest in perm:
                pr_txt = pr_txt.replace(temp_tokens[old_fn], new_fn)
            pr_path.write_text(pr_txt, encoding="utf-8")

            state = vpc.extract_repo_state(repo)
            base_errs = vpc.verify_conservation(
                repo, self.baseline, mode="baseline", mapping_json=self.mapping, extracted_state=state
            )
            self.assertTrue(base_errs, "Baseline mode must flag moved chapter files")
            mig_errs = vpc.verify_conservation(
                repo, self.baseline, mode="migration", mapping_json=self.mapping, extracted_state=state
            )
            self.assertEqual(mig_errs, [], f"Valid 3-chapter permutation failed migration check: {mig_errs}")

    def test_redteam_migration_pocs_fail_closed(self) -> None:
        """Verify all Red-Team migration-mode PoCs fail closed without touching files on disk."""
        # 0. Missing mapping_json in migration mode must fail closed
        errs_nomap = vpc.verify_conservation(
            ROOT, self.baseline, mode="migration", mapping_json=None, extracted_state=self.clean_state
        )
        self.assertTrue(any("requires a valid Option C chapter mapping JSON" in e for e in errs_nomap), errs_nomap)

        # 1. Injecting an extra untagged $$ display equation in migration mode must fail
        st_untagged = copy.deepcopy(self.clean_state)
        st_untagged["zh"]["untagged_display_hashes"].append("d" * 64)
        st_untagged["summary_counts"]["display_equations_untagged_zh"] += 1
        errs = vpc.verify_conservation(
            ROOT, self.baseline, mode="migration", mapping_json=self.mapping, extracted_state=st_untagged
        )
        self.assertTrue(any("Untagged display equation multiset mismatch" in e for e in errs), errs)

        # 2. Bogus unrelated approved_deltas ID must fail closed
        errs = vpc.verify_conservation(
            ROOT,
            self.baseline,
            mode="migration",
            mapping_json=self.mapping,
            approved_deltas={"equations": ["DUMMY_UNRELATED_TAG"]},
            extracted_state=self.clean_state,
        )
        self.assertTrue(any("unknown equation tag" in e for e in errs), errs)

        # 3. Student stubs.py file SHA tampering or dead-code StudentTodoError must fail in migration mode
        st_stub = copy.deepcopy(self.clean_state)
        st_stub["student_stubs"]["files"][0]["sha256"] = "0" * 64
        errs = vpc.verify_conservation(
            ROOT, self.baseline, mode="migration", mapping_json=self.mapping, extracted_state=st_stub
        )
        self.assertTrue(any("Student stubs.py mutated" in e for e in errs), errs)

        # 4. Moving an exercise to an unauthorized chapter (even renumbering its prefix!) must fail in migration mode
        st_ex = copy.deepcopy(self.clean_state)
        st_ex["zh"]["exercises"][0]["file"] = "19_clinical-neuro-and-scientific-acoustics.md"
        st_ex["zh"]["exercises"][0]["id"] = "e19-99"
        st_ex["zh"]["exercises"][0]["heading_code"] = "E19-99"
        st_ex["en"]["exercises"][0]["file"] = "19_clinical-neuro-and-scientific-acoustics.md"
        st_ex["en"]["exercises"][0]["id"] = "e19-99"
        st_ex["en"]["exercises"][0]["heading_code"] = "E19-99"
        errs = vpc.verify_conservation(
            ROOT, self.baseline, mode="migration", mapping_json=self.mapping, extracted_state=st_ex
        )
        self.assertTrue(any("unauthorized chapter" in e for e in errs), errs)

        # 5. Corrupting claim_readings text_sha256 or document ID in migration mode must fail
        st_claim = copy.deepcopy(self.clean_state)
        st_claim["evidence_locks"]["claim_readings"][0]["text_sha256"] = {"zh": "0" * 64, "en": "0" * 64}
        st_claim["evidence_locks"]["claim_readings"][0]["document"] = "deleted_doc_id"
        errs = vpc.verify_conservation(
            ROOT, self.baseline, mode="migration", mapping_json=self.mapping, extracted_state=st_claim
        )
        self.assertTrue(any("text_sha256 mutated" in e for e in errs), errs)
        self.assertTrue(any("unknown manifest document ID" in e for e in errs), errs)


if __name__ == "__main__":
    unittest.main()
