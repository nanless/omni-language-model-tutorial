"""Phase 3 high-bite regression suite for omni-language-model-tutorial.

Covers all 8 Phase 3 contract areas (20 deterministic positive + negative tests):
  1. TestMonotonicEquationSubTags (3 tests: positive, negative mutations, regexes)
  2. TestBuildSiteEquationSubTagAnchoring (2 tests: unit anchor/autolink, live DOM)
  3. TestCh04RankOneErasureContract (1 test: \\tag{4-27a} + DISPLAY_COUNTS[6] + 2x2 worked example)
  4. TestPartIIICausalOrder (2 tests: roadmap/handoffs unified, Ch11 opening no stale RL claim)
  5. TestCh10RLBridgeAndIsolation (2 tests: micro-bridge/5-state card/Eq 10-21 ordering, E10-15 isolation)
  6. TestCoreChapterWorkedExamplesAndDetails (2 tests: <details> offloading, worked math & license links)
  7. TestRealVoiceAudioAndNegativeMutation (4 tests: MANIFEST schema, live HTML parity, synthetic tags, fake.wav rejected)
  8. TestEditorialBilingualAndEvidenceIntegrity (4 tests: zero forbidden calques, zero EN CJK, ref titles & 1131 locks, style_lint)
"""

from __future__ import annotations

import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import build_site, check_exercise_catalog, quality_check, review_bilingual
from scripts.manifest_utils import load_manifest

CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")
FORBIDDEN_ZH_CALQUES = (
    "词元",
    "分词器",
    "屋顶线",
    "预填充",
    "奖励黑客",
    "批大小",
    "反义采样",
    "曝光偏差",
)

from scripts.manifest_utils import (
    chapter_by_code_pkg,
    chapter_by_id,
    chapter_section_prefix,
    chapters_by_code_pkg,
    load_manifest,
)


def _phase3_touched_chapters() -> tuple[str, ...]:
    m = load_manifest()
    return tuple([
        chapter_by_id("overview", m)["file"],
        chapter_by_code_pkg("ch01", m)["file"],
        chapter_by_code_pkg("ch03", m)["file"],
        chapter_by_code_pkg("ch04", m)["file"],
        chapter_by_code_pkg("ch05", m)["file"],
        chapter_by_code_pkg("ch06", m)["file"],
        chapter_by_code_pkg("ch07", m)["file"],
        chapter_by_code_pkg("ch08", m)["file"],
        chapter_by_code_pkg("ch09", m)["file"],
        *(ch["file"] for ch in chapters_by_code_pkg("ch10", m)),
        chapter_by_code_pkg("ch11", m)["file"],
        chapter_by_code_pkg("ch12", m)["file"],
        chapter_by_code_pkg("ch17", m)["file"],
        chapter_by_id("appendix_b", m)["file"],
    ])


PHASE3_TOUCHED_CHAPTERS = _phase3_touched_chapters()


def _read(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


class TestMonotonicEquationSubTags(unittest.TestCase):
    def test_validate_monotonic_positive(self):
        for seq in [
            [("4", 1, ""), ("4", 2, ""), ("4", 2, "a"), ("4", 3, "")],
            [("4", 1, ""), ("4", 1, "a"), ("4", 1, "b"), ("4", 2, "")],
            [("10a", 1, ""), ("10a", 1, "a"), ("10a", 2, "")],
        ]:
            errors: list[str] = []
            quality_check.validate_monotonic_equation_tags(seq, "synthetic.md", errors)
            self.assertEqual(errors, [], f"Unexpected error for {seq}: {errors}")

    def test_validate_monotonic_negative_mutations(self):
        bad_cases = [
            ("b without a", [("4", 27, ""), ("4", 27, "b")]),
            ("a without base", [("4", 27, "a")]),
            ("duplicate sub-tag", [("4", 27, ""), ("4", 27, "a"), ("4", 27, "a")]),
            ("skipped base integer", [("4", 26, ""), ("4", 28, "")]),
            ("mixed prefixes", [("4", 1, ""), ("5", 2, "")]),
            ("sub-tag gap a->c", [("4", 27, ""), ("4", 27, "a"), ("4", 27, "c")]),
            ("wrong base for sub-tag", [("4", 26, ""), ("4", 27, "a")]),
        ]
        for label, seq in bad_cases:
            with self.subTest(case=label):
                errors: list[str] = []
                quality_check.validate_monotonic_equation_tags(seq, "synthetic.md", errors)
                self.assertTrue(errors, f"Expected failure for {label}")

    def test_review_bilingual_and_catalog_subtag_support(self):
        sample = "$$x = 1 \\tag{4-27}$$\n\n$$y = 2 \\tag{4-27a}$$\n"
        displays = review_bilingual.inventory(sample)[1]
        self.assertEqual([t for _, t, _ in displays], ["4-27", "4-27a"])
        self.assertEqual(check_exercise_catalog.expand_reference("Eq. 4-27a"), {"4-27a"})
        self.assertEqual(
            check_exercise_catalog.expand_reference("Eq. 4-27..4-29"),
            {"4-27", "4-28", "4-29"},
        )
        with self.assertRaises(ValueError):
            check_exercise_catalog.expand_reference("Eq. 4-27a..4-29")


class TestBuildSiteEquationSubTagAnchoring(unittest.TestCase):
    def test_anchor_and_autolink_subtag_greedy(self):
        html_zh = "<p>$$a=b \\tag{4-27}$$</p><p>$$c=d \\tag{4-27a}$$</p><p>见式 (4-27a) 与公式（4-27a）以及式 (4-27)。</p>"
        anchored, ids = build_site.anchor_numbered_equations(html_zh)
        self.assertIn("eq-4-27", ids)
        self.assertIn("eq-4-27a", ids)
        self.assertIn('id="eq-4-27a"', anchored)
        linked = build_site.link_equation_references(anchored, ids, english=False)
        self.assertIn('href="#eq-4-27a">式 (4-27a)</a>', linked)
        self.assertIn('href="#eq-4-27a">公式（4-27a）</a>', linked)
        self.assertIn('href="#eq-4-27">式 (4-27)</a>', linked)

        html_en = "<p>$$c=d \\tag{4-27a}$$</p><p>$$e=f \\tag{4-29}$$</p><p>See Eq. (4-27a) and Eqs. (4-27a)–(4-29).</p>"
        anchored_en, ids_en = build_site.anchor_numbered_equations(html_en)
        linked_en = build_site.link_equation_references(anchored_en, ids_en, english=True)
        self.assertIn('href="#eq-4-27a">Eq. (4-27a)</a>', linked_en)
        self.assertIn('href="#eq-4-29"', linked_en)
        self.assertNotIn('href="#eq-4-27">Eq. (4-27a)', linked_en)

    def test_live_ch04_html_anchors_eq_4_27a(self):
        ms_ch = chapter_by_code_pkg("ch04")
        sec_p = chapter_section_prefix(ms_ch)
        for rel in (f"site/{ms_ch['html']}", f"site_en/{ms_ch['html']}"):
            p = ROOT / rel
            self.assertTrue(p.is_file(), f"Missing built site page: {rel}")
            html = p.read_text(encoding="utf-8")
            self.assertIn(f'id="eq-{sec_p}-27a"', html, rel)
            self.assertIn(f'href="#eq-{sec_p}-27a"', html, rel)


class TestCh04RankOneErasureContract(unittest.TestCase):
    def test_ch04_subtag_and_worked_example_bilingual(self):
        ms_ch = chapter_by_code_pkg("ch04")
        sec_p = chapter_section_prefix(ms_ch)
        zh = _read(f"chapters/{ms_ch['file']}")
        en = _read(f"chapters_en/{ms_ch['file']}")
        self.assertEqual(len(re.findall(r"\\tag\{[^}]+\}", zh)), 34)
        self.assertEqual(len(re.findall(r"\\tag\{[^}]+\}", en)), 34)
        self.assertIn(rf"\tag{{{sec_p}-27a}}", zh)
        self.assertIn(rf"\tag{{{sec_p}-27a}}", en)
        self.assertIn(r"2\times 2", zh)
        self.assertIn(r"2\times 2", en)
        self.assertIn("[3.4, 0.8]", zh)
        self.assertIn("[3.4, 0.8]", en)
        self.assertIn("[1.8,-3.6]", zh.replace(" ", ""))
        self.assertIn("[1.8,-3.6]", en.replace(" ", ""))
        self.assertIn("rank-1", en.lower())


class TestPartIIICausalOrder(unittest.TestCase):
    def test_navigation_docs_reflect_ch09_ch11_ch10_ch12(self):
        c09 = r"(?:(?:Ch\.?|Chapter)\s*0?9|第\s*0?9\s*章)"
        c11 = r"(?:(?:Ch\.?|Chapter)\s*11|第\s*11\s*章)"
        c10 = r"(?:(?:Ch\.?|Chapter)\s*10|第\s*10\s*章)"
        c12 = r"(?:(?:Ch\.?|Chapter)\s*12|第\s*12\s*章)"
        local_causal_re = re.compile(
            rf"{c09}[^\n]{{0,180}}{c11}[^\n]{{0,180}}{c10}(?:[^\n]{{0,180}}{c12})?"
        )
        reversed_arrow_re = re.compile(
            r"(?:Ch\.?\s*0?9\s*(?:→|->|➔)\s*Ch\.?\s*10\s*(?:→|->|➔)\s*Ch\.?\s*11"
            r"|第\s*0?9\s*章\s*(?:→|->|➔)\s*第\s*10\s*章\s*(?:→|->|➔)\s*第\s*11\s*章"
            r"|第\s*9\s*[～~-]\s*10\s*章[^\n]{0,40}(?:→|->)[^\n]{0,40}第\s*11"
            r"|Ch\.?\s*9\s*[–-]\s*10[^\n]{0,40}(?:→|->)[^\n]{0,40}Ch\.?\s*11)"
        )
        for rel in (
            "chapters/00_overview.md",
            "chapters_en/00_overview.md",
            "README.md",
            "README_EN.md",
            "chapters/01_problem-definition.md",
            "chapters_en/01_problem-definition.md",
            "chapters/09_data-engineering-and-multimodal-pretraining.md",
            "chapters_en/09_data-engineering-and-multimodal-pretraining.md",
            "chapters/10_sft-preference-and-audio-rl.md",
            "chapters_en/10_sft-preference-and-audio-rl.md",
            "chapters/11_full-duplex-dialogue.md",
            "chapters_en/11_full-duplex-dialogue.md",
            "chapters/12_voice-agent-engineering.md",
            "chapters_en/12_voice-agent-engineering.md",
            f"chapters/{chapter_by_id('appendix_b')['file']}",
            f"chapters_en/{chapter_by_id('appendix_b')['file']}",
            "docs/learning-path.md",
            "docs/learning-path-en.md",
        ):
            text = _read(rel)
            self.assertRegex(text, local_causal_re, f"Bounded causal order Ch09->Ch11->Ch10 missing in {rel}")
            for line in text.splitlines():
                if reversed_arrow_re.search(line):
                    self.assertRegex(
                        line,
                        re.compile(r"(?:数字顺序|章号顺序|物理章号|numeric(?:\s+file)?\s+order|sequential)", re.I),
                        f"Unqualified reversed Ch09->Ch10->Ch11 recommendation in {rel}: {line}",
                    )

        zh_ch10_tail = _read("chapters/10_sft-preference-and-audio-rl.md")[-10000:]
        en_ch10_tail = _read("chapters_en/10_sft-preference-and-audio-rl.md")[-10000:]
        self.assertIn("12_voice-agent-engineering.md", zh_ch10_tail)
        self.assertIn("12_voice-agent-engineering.md", en_ch10_tail)
        self.assertNotIn("Handoff to Chapter 11", en_ch10_tail)

    def test_ch11_opening_no_stale_completed_ch10_claim(self):
        zh_full = _read("chapters/11_full-duplex-dialogue.md")
        en_full = _read("chapters_en/11_full-duplex-dialogue.md")
        zh_head = zh_full[:2500]
        en_head = en_full[:2500]
        stale_zh_re = re.compile(
            r"(?:第\s*9\s*[～~-]\s*10\s*章(?:进一步)?完成了"
            r"|(?:承接|继|完成)[^\n。]{0,25}第\s*10\s*章"
            r"|已归口上一章)"
        )
        stale_en_re = re.compile(
            r"(?:Chapters\s*9\s*(?:[–-]|and)\s*10\s*(?:completed|opened|established)"
            r"|(?:Following|Building on|Having completed)\s+Chapter\s+10"
            r"|previous\s+chapter[^\n.]{0,30}Chapter\s+10)",
            re.I,
        )
        self.assertNotRegex(zh_head, stale_zh_re)
        self.assertNotRegex(zh_full, re.compile(r"已归口上一章"))
        self.assertNotRegex(en_head, stale_en_re)
        self.assertNotRegex(en_full, re.compile(r"previous\s+chapter[^\n.]{0,40}Chapter\s+10", re.I))


class TestCh10RLBridgeAndIsolation(unittest.TestCase):
    def test_ch10_rl_micro_bridge_and_five_state_card(self):
        for rel in (
            "chapters/10_sft-preference-and-audio-rl.md",
            "chapters_en/10_sft-preference-and-audio-rl.md",
        ):
            text = _read(rel)
            self.assertIn("00_math-foundations.md#sec-0-2-6", text, rel)
            self.assertIn("ddof=0", text, rel)
            for state in ("IDLE", "LISTEN", "WAIT", "SPEAK", "DUAL"):
                self.assertIn(state, text, f"{rel} missing state {state}")

    def test_ch10_eq_10_21_ordering_and_e10_15_isolation(self):
        zh = _read("chapters/10_sft-preference-and-audio-rl.md")
        en = _read("chapters_en/10_sft-preference-and-audio-rl.md")
        self.assertNotIn("即 E10-15 设定", zh)
        self.assertNotIn("as in E10-15", en)
        self.assertNotIn("matching E10-15", en)
        for label, text in (("ZH", zh), ("EN", en)):
            pos_eq = text.find(r"\tag{10-21}")
            pos_val = text.find("+1.1902")
            self.assertNotEqual(pos_eq, -1, f"{label} missing \\tag{{10-21}}")
            self.assertNotEqual(pos_val, -1, f"{label} missing +1.1902")
            self.assertLess(pos_eq, pos_val, f"{label} must place \\tag{{10-21}} before +1.1902")
            self.assertIn("+1.0881", text, f"{label} missing E10-15 value +1.0881")
            self.assertIn("0.08571", text, f"{label} missing E10-15 grad norm 0.08571")


class TestCoreChapterWorkedExamplesAndDetails(unittest.TestCase):
    def test_core_chapters_have_collapsible_details_and_license_links(self):
        m = load_manifest()
        detail_names = [
            *(chapter_by_code_pkg(pkg, m)["file"] for pkg in ("ch03", "ch04", "ch05", "ch06", "ch07", "ch08")),
            *(ch["file"] for ch in chapters_by_code_pkg("ch10", m)),
            chapter_by_code_pkg("ch11", m)["file"],
            chapter_by_code_pkg("ch17", m)["file"],
        ]
        license_names = [
            chapter_by_code_pkg(pkg, m)["file"] for pkg in ("ch05", "ch06", "ch07", "ch08", "ch09")
        ]
        ch01_file = chapter_by_code_pkg("ch01", m)["file"]
        for folder in ("chapters", "chapters_en"):
            for name in detail_names:
                rel = f"{folder}/{name}"
                text = _read(rel)
                self.assertIn("<details", text, f"Missing <details> offloading in {rel}")
                self.assertIn("🌱", text, f"Missing dual-track core marker in {rel}")
                self.assertIn("🔬", text, f"Missing dual-track advanced marker in {rel}")

            for name in license_names:
                rel = f"{folder}/{name}"
                text = _read(rel)
                self.assertIn(f"{ch01_file}#sec-1-4-5", text, f"Missing license quick-card link in {rel}")

    def test_ch03_ch05_ch06_ch07_ch08_key_bridges(self):
        m = load_manifest()
        ch03_file = chapter_by_code_pkg("ch03", m)["file"]
        ch03_zh = _read(f"chapters/{ch03_file}")
        ch03_en = _read(f"chapters_en/{ch03_file}")
        self.assertIn("双镜反射", ch03_zh)
        self.assertIn("double-mirror", ch03_en.lower())
        self.assertIn("-0.75", ch03_zh)
        self.assertIn("-0.75", ch03_en)

        asr_file = chapter_by_code_pkg("ch05", m)["file"]
        tts_file = chapter_by_code_pkg("ch06", m)["file"]
        und_file = chapter_by_code_pkg("ch07", m)["file"]
        mus_file = chapter_by_code_pkg("ch08", m)["file"]
        for folder in ("chapters", "chapters_en"):
            ch05 = _read(f"{folder}/{asr_file}")
            self.assertIn("1.2040", ch05)
            self.assertIn("0.1054", ch05)

            ch06 = _read(f"{folder}/{tts_file}")
            self.assertIn("+2.8560", ch06)
            self.assertIn("54.60", ch06)

            ch07 = _read(f"{folder}/{und_file}")
            self.assertIn("+1.95", ch07)
            self.assertRegex(ch07, r"54\.6\s*\\?%")
            if len(chapters_by_code_pkg("ch10", m)) == 1:
                self.assertIn("00_math-foundations.md#sec-0-2-6", ch07)
                self.assertIn("10_sft-preference-and-audio-rl.md#sec-10-4-1", ch07)

            ch08 = _read(f"{folder}/{mus_file}")
            self.assertIn("29.2", ch08)
            self.assertIn("-22.08", ch08)


class TestRealVoiceAudioAndNegativeMutation(unittest.TestCase):
    def test_real_voice_manifest_files_exist_and_nonempty(self):
        manifest_path = ROOT / "assets/audio/real_voice/MANIFEST.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(len(manifest.get("clips", [])), 9)
        for clip in manifest["clips"]:
            wav = ROOT / "assets/audio/real_voice" / clip["file"]
            self.assertTrue(wav.is_file(), f"Missing real-voice WAV: {wav}")
            self.assertGreater(wav.stat().st_size, 44, f"Empty real-voice WAV: {wav}")
            self.assertIn("LibriVox", json.dumps(clip, ensure_ascii=False) + json.dumps(manifest, ensure_ascii=False))

    def test_real_voice_player_parity_zh_en(self):
        audio_re = re.compile(r'<audio\b[^>]*class="audio-sample"[^>]*src="([^"]*real_voice/[^"]+)"', re.I)
        m = load_manifest()
        pages = [
            chapter_by_code_pkg(pkg, m)["html"]
            for pkg in ("ch03", "ch05", "ch06", "ch11", "ch17")
        ]
        all_embedded: set[str] = set()
        for page in pages:
            zh_html = (ROOT / "site" / page).read_text(encoding="utf-8")
            en_html = (ROOT / "site_en" / page).read_text(encoding="utf-8")
            zh_clips = audio_re.findall(zh_html)
            en_clips = audio_re.findall(en_html)
            self.assertEqual(zh_clips, en_clips, f"Real-voice player mismatch on {page}")
            self.assertTrue(zh_clips, f"Expected real-voice audio player on {page}")
            all_embedded.update(Path(c).name for c in zh_clips)
        self.assertEqual(len(all_embedded), 9, f"Expected all 9 real_voice clips embedded, got {sorted(all_embedded)}")

    def test_synthetic_mechanistic_labels_present(self):
        m = load_manifest()
        for name in (
            chapter_by_code_pkg(pkg, m)["file"]
            for pkg in ("ch03", "ch05", "ch06", "ch11", "ch17")
        ):
            self.assertIn("[合成机理听觉示意]", _read(f"chapters/{name}"), name)
            self.assertIn("[Synthetic Mechanistic Audio]", _read(f"chapters_en/{name}"), name)

    def test_verify_site_contract_rejects_unlisted_real_voice_wav(self):
        with tempfile.TemporaryDirectory() as td:
            fake_root = Path(td)
            (fake_root / "chapters").mkdir()
            (fake_root / "codes/chapters/ch00/research").mkdir(parents=True)
            (fake_root / "codes/chapters/ch00/audio").mkdir(parents=True)
            (fake_root / "assets/audio/real_voice").mkdir(parents=True)
            (fake_root / "site").mkdir()
            (fake_root / "assets/audio/real_voice/MANIFEST.json").write_text(
                json.dumps({"clips": []}), encoding="utf-8"
            )
            fake_ch = {
                "file": "00_fake.md",
                "html": "00_fake.html",
                "title": "Fake",
                "short": "Fake",
                "authored": True,
            }
            (fake_root / "chapters/00_fake.md").write_text(
                "[bad](../assets/audio/real_voice/fake.wav)\n", encoding="utf-8"
            )
            fake_manifest = {
                "chapters": [fake_ch],
                "research_handbooks": [],
                "figures": [],
                "quality_floors": {
                    "min_chapters": 1,
                    "min_research_handbooks": 0,
                    "min_audio_wavs": 0,
                },
            }
            errors: list[str] = []
            quality_check.verify_site_contract(
                fake_root / "site",
                fake_manifest,
                expected_digest="dummy",
                errors=errors,
                chapters_md_dir=fake_root / "chapters",
                expected_min_eq_anchors=0,
                check_audio_wav_inventory=True,
                root=fake_root,
            )
            self.assertTrue(
                any("fake.wav" in e and "MANIFEST.json" in e for e in errors),
                f"Expected MANIFEST.json rejection for fake.wav, got {errors}",
            )


class TestEditorialBilingualAndEvidenceIntegrity(unittest.TestCase):
    def test_zero_forbidden_zh_calques_in_touched_chapters(self):
        for name in PHASE3_TOUCHED_CHAPTERS:
            text = _read(f"chapters/{name}")
            for term in FORBIDDEN_ZH_CALQUES:
                self.assertNotIn(term, text, f"Forbidden calque {term!r} found in chapters/{name}")

    def test_en_chapters_and_search_index_zero_stray_cjk(self):
        from scripts import language_bars

        for p in sorted((ROOT / "chapters_en").glob("*.md")):
            body = language_bars.strip_language_bar(p.read_text(encoding="utf-8"))
            hits = CJK_RE.findall(body)
            self.assertEqual(hits, [], f"Stray CJK in {p.name}: {hits[:8]}")
        search_idx_en = _read("site_en/search_index.js")
        self.assertEqual(CJK_RE.findall(search_idx_en), [], "Stray CJK found in site_en/search_index.js")

    def test_reference_titles_and_evidence_relocate_check(self):
        from scripts import relocate_evidence_lines

        ref_titles = json.loads((ROOT / "reports/reference_titles.json").read_text(encoding="utf-8"))
        self.assertEqual(len(ref_titles), 892)
        report = relocate_evidence_lines.relocate_workspace(ROOT, mode="check")
        self.assertEqual(report.status, "ok")
        self.assertEqual(report.unchanged_count, 1131)
        self.assertEqual(report.errors, [])

    def test_style_lint_zero_errors_and_soft_warnings_on_phase3_chapters(self):
        from scripts import style_lint

        manifest = load_manifest()
        thresholds = style_lint.LintThresholds.from_manifest(manifest)
        for folder, is_en in (("chapters", False), ("chapters_en", True)):
            for name in PHASE3_TOUCHED_CHAPTERS:
                path = ROOT / folder / name
                text = path.read_text(encoding="utf-8")
                rep = style_lint.lint_text(
                    text,
                    path.relative_to(ROOT).as_posix(),
                    english=is_en,
                    manifest=manifest,
                    thresholds=thresholds,
                )
                self.assertEqual(rep.hard_fails, [], f"style_lint hard fail in {folder}/{name}: {rep.hard_fails}")
                self.assertEqual(rep.soft_warnings, [], f"style_lint soft warn in {folder}/{name}: {rep.soft_warnings}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
