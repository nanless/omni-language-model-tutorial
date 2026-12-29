"""Phase 3 high-bite regression suite for omni-language-model-tutorial.

Covers all 8 Phase 3 contract areas (20 deterministic positive + negative tests):
  1. TestMonotonicEquationSubTags (3 tests: positive, negative mutations, regexes)
  2. TestBuildSiteEquationSubTagAnchoring (2 tests: unit anchor/autolink, live DOM)
  3. TestCh04RankOneErasureContract (1 test: Ch06 eq-6-27..6-33 bilingual symmetry + 2x2 Gated DeltaNet worked example)
  4. TestPartIIICausalOrder (2 tests: roadmap/handoffs unified, Ch11 opening no stale RL claim)
  5. TestCh10RLBridgeAndIsolation (2 tests: Ch13 RL core bridge / Ch09 5-state contract / Eq 13-12 ordering, E13-05 isolation)
  6. TestCoreChapterWorkedExamplesAndDetails (2 tests: <details> offloading & zero decorative emojis, worked math & license links)
  7. TestRealVoiceAudioAndNegativeMutation (4 tests: MANIFEST schema, live HTML parity, 18 real-source masters + 2 clinical synthetic clips, fake.wav rejected)
  8. TestEditorialBilingualAndEvidenceIntegrity (4 tests: zero forbidden calques, zero EN CJK, 831 ref titles & >=1050 locks, style_lint)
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
from scripts.manifest_utils import (
    chapter_by_code_pkg,
    chapter_by_id,
    chapter_section_prefix,
    chapters_by_code_pkg,
    is_v3_active,
    load_manifest,
)

IS_V3_ACTIVE = is_v3_active()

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


def _phase3_touched_chapters() -> tuple[str, ...]:
    m = load_manifest()
    if is_v3_active(m):
        return tuple(ch["file"] for ch in m["chapters"])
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

    def test_live_ch04_html_anchors_eq_6_27_and_33_symmetric(self):
        if IS_V3_ACTIVE:
            ms_ch = chapter_by_id("ch12")
            sec_p = chapter_section_prefix(ms_ch)
            zh_tags = re.findall(r"\\tag\{([^}]+)\}", _read(f"chapters/{ms_ch['file']}"))
            self.assertEqual(zh_tags, [f"{sec_p}-{i}" for i in range(1, len(zh_tags) + 1)])
            self.assertGreaterEqual(len(zh_tags), 15)
            for rel in (f"site/{ms_ch['html']}", f"site_en/{ms_ch['html']}"):
                p = ROOT / rel
                self.assertTrue(p.is_file(), f"Missing built site page: {rel}")
                html = p.read_text(encoding="utf-8")
                for tag in zh_tags:
                    self.assertIn(f'id="eq-{tag}"', html, f"Missing eq-{tag} in {rel}")
            return

        ms_ch = chapter_by_code_pkg("ch04")
        sec_p = chapter_section_prefix(ms_ch)
        for rel in (f"site/{ms_ch['html']}", f"site_en/{ms_ch['html']}"):
            p = ROOT / rel
            self.assertTrue(p.is_file(), f"Missing built site page: {rel}")
            html = p.read_text(encoding="utf-8")
            # Legacy sub-tag eq-6-27a was retired into clean sequential 6-1..6-33 numbering
            self.assertNotIn(f'id="eq-{sec_p}-27a"', html, rel)
            self.assertIn(f'id="eq-{sec_p}-27"', html, rel)
            self.assertIn(f'id="eq-{sec_p}-28"', html, rel)
            self.assertIn(f'href="#eq-{sec_p}-28"', html, rel)
            for idx in range(1, 34):
                self.assertIn(f'id="eq-{sec_p}-{idx}"', html, f"Missing eq-{sec_p}-{idx} in {rel}")


class TestCh04RankOneErasureContract(unittest.TestCase):
    def test_ch04_subtag_and_worked_example_bilingual(self):
        if IS_V3_ACTIVE:
            ms_ch = chapter_by_id("ch12")
            sec_p = chapter_section_prefix(ms_ch)
            zh = _read(f"chapters/{ms_ch['file']}")
            en = _read(f"chapters_en/{ms_ch['file']}")
            zh_tags = re.findall(r"\\tag\{([^}]+)\}", zh)
            en_tags = re.findall(r"\\tag\{([^}]+)\}", en)
            self.assertEqual(zh_tags, en_tags, "ZH and EN Ch12 equation tag orders diverged")
            self.assertEqual(zh_tags, [f"{sec_p}-{i}" for i in range(1, len(zh_tags) + 1)])
            self.assertGreaterEqual(len(zh_tags), 15)
            for token in ("Gated DeltaNet", "TMRoPE"):
                self.assertIn(token, zh)
                self.assertIn(token, en)
            return

        ms_ch = chapter_by_code_pkg("ch04")
        sec_p = chapter_section_prefix(ms_ch)
        zh = _read(f"chapters/{ms_ch['file']}")
        en = _read(f"chapters_en/{ms_ch['file']}")
        expected_tags = [f"{sec_p}-{i}" for i in range(1, 34)]
        zh_tags = re.findall(r"\\tag\{([^}]+)\}", zh)
        en_tags = re.findall(r"\\tag\{([^}]+)\}", en)
        self.assertEqual(len(zh_tags), 33)
        self.assertEqual(zh_tags, en_tags, "ZH and EN Ch06 equation tag orders diverged")
        self.assertEqual(set(zh_tags), set(expected_tags), f"Ch06 equation tag set mismatch: {zh_tags}")
        self.assertNotIn(rf"\tag{{{sec_p}-27a}}", zh)
        self.assertNotIn(rf"\tag{{{sec_p}-27a}}", en)
        self.assertIn(rf"\tag{{{sec_p}-27}}", zh)
        self.assertIn(rf"\tag{{{sec_p}-27}}", en)
        self.assertIn(r"2\times 2", zh)
        self.assertIn(r"2\times 2", en)
        self.assertIn("Gated DeltaNet", zh)
        self.assertIn("Gated DeltaNet", en)
        self.assertIn("DeltaNet", en)


class TestPartIIICausalOrder(unittest.TestCase):
    def test_navigation_docs_reflect_ch09_ch11_ch10_ch12(self):
        stale_jump_re = re.compile(
            r"09\s*(?:→|->|➔)\s*11\s*(?:→|->|➔)\s*10\s*(?:→|->|➔)\s*12"
        )
        if IS_V3_ACTIVE:
            nav_files = (
                "chapters/00_overview.md",
                "chapters_en/00_overview.md",
                "README.md",
                "README_EN.md",
                "chapters/01_problem-definition.md",
                "chapters_en/01_problem-definition.md",
                "chapters/18_full-duplex-16step-webrtc-svad.md",
                "chapters_en/18_full-duplex-16step-webrtc-svad.md",
                "chapters/21_voice-agents-frameworks-edge-cases.md",
                "chapters_en/21_voice-agents-frameworks-edge-cases.md",
                "chapters/24_multimodal-sft-offline-preference.md",
                "chapters_en/24_multimodal-sft-offline-preference.md",
                "chapters/25_audio-online-rl-optimizers.md",
                "chapters_en/25_audio-online-rl-optimizers.md",
                "chapters/26_audio-online-rl-domains.md",
                "chapters_en/26_audio-online-rl-domains.md",
                f"chapters/{chapter_by_id('appendix_b')['file']}",
                f"chapters_en/{chapter_by_id('appendix_b')['file']}",
            )
            for rel in nav_files:
                self.assertNotRegex(_read(rel), stale_jump_re, f"Stale jump banner 09->11->10->12 in {rel}")
            self.assertIn("26_audio-online-rl-domains.md", _read("chapters/25_audio-online-rl-optimizers.md")[-10000:])
            self.assertIn("26_audio-online-rl-domains.md", _read("chapters_en/25_audio-online-rl-optimizers.md")[-10000:])
            self.assertIn("21_voice-agents-frameworks-edge-cases.md", _read("chapters/20_full-duplex-bypass-ssm-frontiers.md")[-10000:])
            self.assertIn("21_voice-agents-frameworks-edge-cases.md", _read("chapters_en/20_full-duplex-bypass-ssm-frontiers.md")[-10000:])
            return

        for rel in (
            "chapters/00_overview.md",
            "chapters_en/00_overview.md",
            "README.md",
            "README_EN.md",
            "chapters/01_problem-definition.md",
            "chapters_en/01_problem-definition.md",
            "chapters/09_full-duplex-dialogue.md",
            "chapters_en/09_full-duplex-dialogue.md",
            "chapters/10_voice-agent-engineering.md",
            "chapters_en/10_voice-agent-engineering.md",
            "chapters/11_data-engineering-and-multimodal-pretraining.md",
            "chapters_en/11_data-engineering-and-multimodal-pretraining.md",
            "chapters/12_multimodal-sft-and-preference.md",
            "chapters_en/12_multimodal-sft-and-preference.md",
            "chapters/13_audio-reinforcement-learning.md",
            "chapters_en/13_audio-reinforcement-learning.md",
            f"chapters/{chapter_by_id('appendix_b')['file']}",
            f"chapters_en/{chapter_by_id('appendix_b')['file']}",
        ):
            text = _read(rel)
            self.assertNotRegex(text, stale_jump_re, f"Stale jump banner 09->11->10->12 in {rel}")

        zh_ch12_tail = _read("chapters/12_multimodal-sft-and-preference.md")[-10000:]
        en_ch12_tail = _read("chapters_en/12_multimodal-sft-and-preference.md")[-10000:]
        self.assertIn("13_audio-reinforcement-learning.md", zh_ch12_tail)
        self.assertIn("13_audio-reinforcement-learning.md", en_ch12_tail)

        zh_ch13_tail = _read("chapters/13_audio-reinforcement-learning.md")[-10000:]
        en_ch13_tail = _read("chapters_en/13_audio-reinforcement-learning.md")[-10000:]
        self.assertIn("14_streaming-serving-edge.md", zh_ch13_tail)
        self.assertIn("14_streaming-serving-edge.md", en_ch13_tail)

    def test_ch11_opening_no_stale_completed_ch10_claim(self):
        duplex_fn = "18_full-duplex-16step-webrtc-svad.md" if IS_V3_ACTIVE else "09_full-duplex-dialogue.md"
        zh_full = _read(f"chapters/{duplex_fn}")
        en_full = _read(f"chapters_en/{duplex_fn}")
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
        if IS_V3_ACTIVE:
            for folder in ("chapters", "chapters_en"):
                ch25 = _read(f"{folder}/25_audio-online-rl-optimizers.md")
                ch26 = _read(f"{folder}/26_audio-online-rl-domains.md")
                self.assertIn("ddof=0", ch25, f"{folder}/25_audio-online-rl-optimizers.md")
                for term in ("GRPO", "GSPO", "DiffRO"):
                    self.assertIn(term, ch25, f"{folder}/25 missing RL optimizer {term}")
                self.assertIn("18_full-duplex-16step-webrtc-svad.md", ch26, f"{folder}/26")
                for term in ("DuplexPO", "FCDR", "MGRD"):
                    self.assertIn(term, ch26, f"{folder}/26 missing RL domain term {term}")

                ch18 = _read(f"{folder}/18_full-duplex-16step-webrtc-svad.md")
                for state in ("LISTEN", "SPEAK", "DUAL"):
                    self.assertIn(state, ch18, f"{folder}/18 missing canonical duplex state {state}")
            return

        for rel in (
            "chapters/13_audio-reinforcement-learning.md",
            "chapters_en/13_audio-reinforcement-learning.md",
        ):
            text = _read(rel)
            self.assertIn("09_full-duplex-dialogue.md", text, rel)
            self.assertIn("ddof=0", text, rel)
            for term in ("DuplexPO", "FCDR", "MGRD", "GRPO", "GSPO", "DiffRO"):
                self.assertIn(term, text, f"{rel} missing core RL bridge term {term}")

        # Full-duplex 5-state machine contract lives canonically in Ch09
        for rel in (
            "chapters/09_full-duplex-dialogue.md",
            "chapters_en/09_full-duplex-dialogue.md",
        ):
            text = _read(rel)
            for state in ("LISTEN", "SPEAK", "DUAL"):
                self.assertIn(state, text, f"{rel} missing canonical duplex state {state}")

    def test_ch10_eq_10_21_ordering_and_e10_15_isolation(self):
        if IS_V3_ACTIVE:
            for folder, ex_folder in (("chapters", "exercises"), ("chapters_en", "exercises_en")):
                ch25 = _read(f"{folder}/25_audio-online-rl-optimizers.md")
                ch26 = _read(f"{folder}/26_audio-online-rl-domains.md")
                ex25 = _read(f"{ex_folder}/ex25_audio-online-rl-optimizers.md")
                ex26 = _read(f"{ex_folder}/ex26_audio-online-rl-domains.md")
                for forbidden in ("即 E13-05 设定", "as in E13-05", "matching E13-05"):
                    self.assertNotIn(forbidden, ch25 + "\n" + ch26)
                self.assertIn(r"\tag{25-1}", ch25)
                self.assertIn(r"\tag{26-1}", ch26)
                self.assertIn('id="e25-01"', ex25)
                self.assertIn('id="e26-01"', ex26)
            return

        zh = _read("chapters/13_audio-reinforcement-learning.md")
        en = _read("chapters_en/13_audio-reinforcement-learning.md")
        zh_ex = _read("exercises/ex13_audio-reinforcement-learning.md")
        en_ex = _read("exercises_en/ex13_audio-reinforcement-learning.md")
        self.assertNotIn("即 E13-05 设定", zh)
        self.assertNotIn("as in E13-05", en)
        self.assertNotIn("matching E13-05", en)
        for label, body, ex_body in (("ZH", zh, zh_ex), ("EN", en, en_ex)):
            self.assertIn(r"\tag{13-12}", body, f"{label} missing \\tag{{13-12}}")
            self.assertIn("+1.0881", body + "\n" + ex_body, f"{label} missing E13-05 value +1.0881")
            self.assertIn("0.08571", body + "\n" + ex_body, f"{label} missing E13-05 grad norm 0.08571")


class TestCoreChapterWorkedExamplesAndDetails(unittest.TestCase):
    DECORATIVE_EMOJI_RE = re.compile(r"[\U0001F300-\U0001FAFF]")

    def test_core_chapters_have_collapsible_details_and_license_links(self):
        from scripts import language_bars

        m = load_manifest()
        if IS_V3_ACTIVE:
            detail_names = [c["file"] for c in m["chapters"] if 1 <= int(c["topic_no"]) <= 37]
            license_names = [
                "17_pluggable-speech-output-codecs.md",
                "28_forgery-localization-watermarks.md",
                "30_corpora-understanding-annotations.md",
                "31_eval-principles-anti-shortcuts.md",
                "35_elective-modern-acoustic-generation.md",
                "36_elective-music-sfx-av-separation.md",
            ]
        else:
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
        for folder, ex_folder in (("chapters", "exercises"), ("chapters_en", "exercises_en")):
            for name in detail_names:
                rel = f"{folder}/{name}"
                text = _read(rel)
                ex_path = ROOT / ex_folder / f"ex{name}"
                combined = text + ("\n" + ex_path.read_text(encoding="utf-8") if ex_path.is_file() else "")
                self.assertIn("<details", combined, f"Missing <details> offloading in {rel} / ex{name}")
                # G5 editorial rule: zero decorative emojis (🌱, 🔬, etc.) in chapter bodies
                body = language_bars.strip_language_bar(text)
                decor_hits = self.DECORATIVE_EMOJI_RE.findall(body)
                self.assertEqual(decor_hits, [], f"Forbidden decorative emoji(s) in {rel}: {decor_hits[:8]}")

            for name in license_names:
                rel = f"{folder}/{name}"
                text = _read(rel)
                has_license_anchor = (
                    f"{ch01_file}#sec-1-4-5" in text
                    or "06_benchmarks_errata_and_licenses.md" in text
                    or "ecosystem.html" in text
                    or "HB-06" in text
                )
                self.assertTrue(
                    has_license_anchor,
                    f"Missing license quick-card or HB-06/ecosystem link in {rel}",
                )

    def test_ch03_ch05_ch06_ch07_ch08_key_bridges(self):
        m = load_manifest()
        if IS_V3_ACTIVE:
            for folder, ex_folder in (("chapters", "exercises"), ("chapters_en", "exercises_en")):
                ch35 = _read(f"{folder}/35_elective-modern-acoustic-generation.md") + "\n" + _read(f"{ex_folder}/ex35_elective-modern-acoustic-generation.md")
                self.assertIn("97.0", ch35)
                self.assertIn("OT-CFM", ch35)
                ch36 = _read(f"{folder}/36_elective-music-sfx-av-separation.md") + "\n" + _read(f"{ex_folder}/ex36_elective-music-sfx-av-separation.md")
                self.assertIn("-22.08", ch36)
            return

        ch03_file = chapter_by_code_pkg("ch03", m)["file"]
        ch03_zh = _read(f"chapters/{ch03_file}") + "\n" + _read(f"exercises/ex{ch03_file}")
        ch03_en = _read(f"chapters_en/{ch03_file}") + "\n" + _read(f"exercises_en/ex{ch03_file}")
        self.assertIn("双镜反射", ch03_zh)
        self.assertRegex(ch03_en.lower(), r"householder|reflection")
        self.assertIn("-0.75", ch03_zh)
        self.assertIn("-0.75", ch03_en)

        tts_file = chapter_by_code_pkg("ch06", m)["file"]
        und_file = chapter_by_code_pkg("ch07", m)["file"]
        mus_file = chapter_by_code_pkg("ch08", m)["file"]
        for folder, ex_folder in (("chapters", "exercises"), ("chapters_en", "exercises_en")):
            ch06 = _read(f"{folder}/{tts_file}") + "\n" + _read(f"{ex_folder}/ex{tts_file}")
            self.assertIn("2.7726", ch06)
            self.assertIn("97.0", ch06)

            ch07 = _read(f"{folder}/{und_file}") + "\n" + _read(f"{ex_folder}/ex{und_file}")
            self.assertIn("0.6617", ch07)
            self.assertIn("1.08%", ch07)
            self.assertIn("0.8000", ch07)

            ch08 = _read(f"{folder}/{mus_file}") + "\n" + _read(f"{ex_folder}/ex{mus_file}")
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
        audio_re = re.compile(r'<audio\b[^>]*class="audio-sample"[^>]*src="([^"]*real_voice/rv_\d+_\d+\.wav)"', re.I)
        m = load_manifest()
        if IS_V3_ACTIVE:
            # Verify 1:1 ZH/EN audio-sample player parity across all 44 built chapter pages + real_voice clips in Ch35
            all_audio_re = re.compile(r'<audio\b[^>]*class="audio-sample"[^>]*src="([^"]+)"', re.I)
            total_players = 0
            for ch in m["chapters"]:
                page = ch["html"]
                zh_clips = all_audio_re.findall((ROOT / "site" / page).read_text(encoding="utf-8"))
                en_clips = all_audio_re.findall((ROOT / "site_en" / page).read_text(encoding="utf-8"))
                self.assertEqual(zh_clips, en_clips, f"Audio player parity mismatch on {page}")
                total_players += len(zh_clips)
            self.assertGreaterEqual(total_players, 157)
            ch35_rv = audio_re.findall((ROOT / "site/35_elective-modern-acoustic-generation.html").read_text(encoding="utf-8"))
            self.assertGreaterEqual(len(ch35_rv), 2)
            return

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

    def test_real_source_master_and_clinical_synthetic_declarations(self):
        # 18 bundled real-source master clips on disk
        dl_dir = ROOT / "assets/audio/real_voice/downloaded"
        master_wavs = sorted(dl_dir.glob("*.wav"))
        self.assertEqual(len(master_wavs), 18, f"Expected 18 real-source master WAVs, found {len(master_wavs)}")
        for wav in master_wavs:
            self.assertGreater(wav.stat().st_size, 44, f"Empty real-source master WAV: {wav}")
        for ledger in ("speech_sources.json", "scene_sources.json"):
            self.assertTrue((dl_dir / ledger).is_file(), f"Missing real-source ledger: {ledger}")

        # HB-05 bilingual Audio Pack v2 & 18 real-source masters -> 112 contrastive WAVs declaration
        hb05_zh = _read("codes/chapters/ch00/research/05_exercises_audio_and_labs.md")
        hb05_en = _read("codes/chapters/ch00/research_en/05_exercises_audio_and_labs.md")
        self.assertIn("Audio Pack v2", hb05_zh)
        self.assertIn("112", hb05_zh)
        self.assertIn("Audio Pack v2", hb05_en)
        self.assertIn("112", hb05_en)

        if IS_V3_ACTIVE:
            # Clinical/neuro/scientific acoustics lives as a bilingual extension page in v3.0
            ext_zh = ROOT / "docs/extensions/clinical-neuro-scientific-acoustics.md"
            ext_en = ROOT / "docs/extensions/clinical-neuro-scientific-acoustics_EN.md"
            self.assertTrue(ext_zh.is_file() and ext_zh.stat().st_size > 1000)
            self.assertTrue(ext_en.is_file() and ext_en.stat().st_size > 1000)
            # 120 real-world benchmark Opus clips manifest exists and is valid
            rb_manifest = json.loads((ROOT / "assets/audio/real_bench/MANIFEST_REAL.json").read_text(encoding="utf-8"))
            self.assertEqual(len(rb_manifest.get("clips", [])), 120)
            return

        # Ch20 bilingual clinical disclosure: 8 real-source-derived + 2 synthetic cough/wheeze clips
        ch20_zh = _read("chapters/20_clinical-neuro-and-scientific-acoustics.md")
        ch20_en = _read("chapters_en/20_clinical-neuro-and-scientific-acoustics.md")
        self.assertIn("ch19_respiratory_dry_cough.wav", ch20_zh)
        self.assertIn("机理合成", ch20_zh)
        self.assertRegex(ch20_en, r"`?8`?\s*real-source-derived\s*\+\s*only\s*`?2`?\s*synthetic\s*cough/wheeze")

        # Legacy 5 real-voice chapters still carry explicit audio provenance / Audio Pack v2 labels
        m = load_manifest()
        zh_label_re = re.compile(r"合成机理|机理合成|真实母源|真实四声母源|真实人声|真实朗读|Audio Pack v2")
        en_label_re = re.compile(r"synthetic\s+mechanis|mechanism\s+synth|real\s+(?:speech|human|voice|tonal)|Audio Pack v2", re.I)
        for name in (
            chapter_by_code_pkg(pkg, m)["file"]
            for pkg in ("ch03", "ch05", "ch06", "ch11", "ch17")
        ):
            self.assertRegex(_read(f"chapters/{name}"), zh_label_re, f"Missing ZH audio provenance label in {name}")
            self.assertRegex(_read(f"chapters_en/{name}"), en_label_re, f"Missing EN audio provenance label in {name}")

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
            from unittest.mock import patch

            with patch(
                "scripts.legacy_redirects.load_redirect_spec",
                return_value={"active_redirects": {}, "in_page_fragment_redirects": {}},
            ):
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
        self.assertEqual(len(ref_titles), 832)
        report = relocate_evidence_lines.relocate_workspace(ROOT, mode="check")
        self.assertEqual(report.status, "ok")
        self.assertEqual(report.relocated_count, 0)
        self.assertGreaterEqual(report.unchanged_count, 1050)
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
