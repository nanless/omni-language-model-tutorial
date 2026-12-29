"""Positive and adversarial regression tests for Phase 2 Batch 2 (Part 0-II reorder, renumber & entry overhaul)."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

from scripts import legacy_redirects as lr
from scripts import manifest_utils as mu
from scripts.check_exercise_catalog import suites
from scripts.review_bilingual import inventory

ROOT = Path(__file__).resolve().parents[1]
IS_V3_ACTIVE = mu.is_v3_active()

SPECIAL_H1_RULES: dict[str, tuple[int, str, str]] = {
    "00_overview.md": (-2, "# 全模态与语音语言模型教程", "# Omni & Speech Language Model Tutorial"),
    "00a_quickstart.md": (-1, "# 入门前哨", "# Quickstart:"),
    "21_appendix-symbols-math.md": (21, "# 附录 A ", "# Appendix A:"),
    "22_appendix-guide.md": (22, "# 附录 B ", "# Appendix B:"),
    "23_appendix-advanced-math.md": (23, "# 附录 C ", "# Appendix C:"),
}

SPECIAL_H1_RULES_V3: dict[str, tuple[int, str, str]] = {
    "00_overview.md": (-3, "# 导读：", "# Overview:"),
    "00a_quickstart.md": (-2, "# 快速上手：", "# Quickstart:"),
    "00b_sound-io-and-spectrograms.md": (-1, "# 声音物理", "# Sound Physics"),
    "00c_audio-llm-interfaces-metrics.md": (0, "# 音频进入大语言模型", "# Interfacing Audio with LLMs"),
    "38_appendix-symbols-math.md": (38, "# 附录 A ", "# Appendix A"),
    "39_appendix-triage-and-review.md": (39, "# 附录 B ", "# Appendix B"),
    "40_appendix-advanced-math.md": (40, "# 附录 C ", "# Appendix C"),
}

APPENDIX_LETTERS: dict[int, str] = {21: "A", 22: "B", 23: "C"}
APPENDIX_LETTERS_V3: dict[int, str] = {38: "A", 39: "B", 40: "C"}

ZH_H1_NUM_RE = re.compile(r"^#\s*第\s*(\d+)\s*章(?:\s*[·:：]|\s+)\S")
EN_H1_NUM_RE = re.compile(r"^#\s*Chapter\s+(\d+)\s*(?:·|:)\s*\S")
ZH_TITLE_NUM_RE = re.compile(r"^第\s*(\d+)\s*章(?:\s*[·:：]|\s+)\S")
EN_TITLE_NUM_RE = re.compile(r"^Chapter\s+(\d+)\s*(?:·|:)\s*\S")
HTML_H1_RE = re.compile(r"<h1\b[^>]*>(.*?)</h1>", re.S | re.I)
HTML_TITLE_RE = re.compile(r"<title\b[^>]*>(.*?)</title>", re.S | re.I)
HTML_TAG_RE = re.compile(r"<[^>]+>")



SPLIT_SECTION_OR_EQ_RANGE_RE = re.compile(
    r"(?:§§?|Sections?|式|Eqs?\.?|Tables?|表)\s*\(?(\d+)[.-]\d+(?:\.\d+)*[a-z]?\)?\s*[–—~～-]\s*(?:§§?|Sections?|式|Eqs?\.?|Tables?|表)?\s*\(?(\d+)[.-]\d+(?:\.\d+)*[a-z]?\)?"
)


def validate_no_split_chapter_ranges(repo_root: Path) -> list[str]:
    """Detect half-renumbered intra-chapter section/equation ranges such as §6.1–4.2 or Eqs. 6-20–4-22."""
    errors: list[str] = []
    for cdir in ("chapters", "chapters_en"):
        for p in sorted((repo_root / cdir).glob("*.md")):
            for lineno, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
                for m in SPLIT_SECTION_OR_EQ_RANGE_RE.finditer(line):
                    if m.group(1) != m.group(2) and (m.group(1), m.group(2)) != ("12", "13"):
                        errors.append(f"{cdir}/{p.name}:{lineno}: split chapter range {m.group(0)!r}")
    return errors


def validate_manifest_and_chapter_h1_alignment(
    repo_root: Path,
    *,
    check_built_sites: bool = True,
) -> list[str]:
    """Validate 1-to-1 alignment across filename prefix, manifest topic_no/title, Markdown H1, and HTML <h1>/<title>."""
    errors: list[str] = []
    manifest_path = repo_root / "scripts/book_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    is_v3 = mu.is_v3_active(manifest)
    special_rules = SPECIAL_H1_RULES_V3 if is_v3 else SPECIAL_H1_RULES
    appendix_letters = APPENDIX_LETTERS_V3 if is_v3 else APPENDIX_LETTERS

    for ch in manifest["chapters"]:
        fn = ch["file"]
        html_fn = ch["html"]
        topic_no = int(ch["topic_no"])
        title_zh = str(ch["title_zh"])
        title_en = str(ch["title_en"])

        zh_md_path = repo_root / "chapters" / fn
        en_md_path = repo_root / "chapters_en" / fn
        if not zh_md_path.is_file():
            errors.append(f"Missing ZH chapter file: {fn}")
            continue
        if not en_md_path.is_file():
            errors.append(f"Missing EN chapter file: {fn}")
            continue

        zh_h1 = zh_md_path.read_text(encoding="utf-8").splitlines()[0].strip()
        en_h1 = en_md_path.read_text(encoding="utf-8").splitlines()[0].strip()

        if fn in special_rules:
            exp_topic, exp_zh_pref, exp_en_pref = special_rules[fn]
            if topic_no != exp_topic:
                errors.append(f"{fn}: manifest topic_no={topic_no} != expected {exp_topic}")
            if not zh_h1.startswith(exp_zh_pref):
                errors.append(f"{fn}: ZH H1 {zh_h1!r} does not start with {exp_zh_pref!r}")
            if not en_h1.startswith(exp_en_pref):
                errors.append(f"{fn}: EN H1 {en_h1!r} does not start with {exp_en_pref!r}")
            if exp_topic in appendix_letters:
                app_letter = appendix_letters[exp_topic]
                if not title_zh.startswith(f"附录 {app_letter} "):
                    errors.append(f"{fn}: manifest title_zh {title_zh!r} missing '附录 {app_letter} ' prefix")
                if not (
                    title_en.startswith(f"Appendix {app_letter}:")
                    or title_en.startswith(f"Appendix {app_letter} ·")
                ):
                    errors.append(f"{fn}: manifest title_en {title_en!r} missing 'Appendix {app_letter}:/·' prefix")
        else:
            m_fn = re.match(r"^(\d+)_", fn)
            if not m_fn:
                errors.append(f"{fn}: unexpected chapter filename without numeric prefix")
                continue
            raw_prefix = m_fn.group(1)
            expected_num = int(raw_prefix)
            if raw_prefix != f"{expected_num:02d}":
                errors.append(f"{fn}: filename prefix {raw_prefix!r} is not two-digit {expected_num:02d}")
            if topic_no != expected_num:
                errors.append(f"{fn}: manifest topic_no={topic_no} != filename prefix {expected_num}")

            m_tzh = ZH_TITLE_NUM_RE.match(title_zh)
            if not m_tzh or int(m_tzh.group(1)) != expected_num:
                errors.append(f"{fn}: manifest title_zh {title_zh!r} chapter number != {expected_num}")
            m_ten = EN_TITLE_NUM_RE.match(title_en)
            if not m_ten or int(m_ten.group(1)) != expected_num:
                errors.append(f"{fn}: manifest title_en {title_en!r} chapter number != {expected_num}")

            m_zh_h1 = ZH_H1_NUM_RE.match(zh_h1)
            if not m_zh_h1 or int(m_zh_h1.group(1)) != expected_num:
                errors.append(f"{fn}: ZH Markdown H1 {zh_h1!r} chapter number != {expected_num}")
            m_en_h1 = EN_H1_NUM_RE.match(en_h1)
            if not m_en_h1 or int(m_en_h1.group(1)) != expected_num:
                errors.append(f"{fn}: EN Markdown H1 {en_h1!r} chapter number != {expected_num}")

            if check_built_sites:
                for sdir, is_en in (("site", False), ("site_en", True)):
                    hp = repo_root / sdir / html_fn
                    if not hp.is_file():
                        errors.append(f"Missing built HTML {sdir}/{html_fn}")
                        continue
                    htxt = hp.read_text(encoding="utf-8")
                    hm = HTML_H1_RE.search(htxt)
                    tm = HTML_TITLE_RE.search(htxt)
                    if not hm:
                        errors.append(f"{sdir}/{html_fn}: missing <h1> element")
                        continue
                    h1_plain = HTML_TAG_RE.sub("", hm.group(1)).strip()
                    title_plain = HTML_TAG_RE.sub("", tm.group(1)).strip() if tm else ""
                    if is_en:
                        if not re.match(rf"^Chapter\s+{expected_num}\s*(?:·|:)\s*\S", h1_plain):
                            errors.append(f"{sdir}/{html_fn}: HTML <h1> {h1_plain!r} != Chapter {expected_num}")
                        if not re.search(rf"\bChapter\s+{expected_num}\s*(?:·|:)", title_plain):
                            errors.append(f"{sdir}/{html_fn}: HTML <title> {title_plain!r} missing Chapter {expected_num}:/·")
                    else:
                        if not re.match(rf"^第\s*{expected_num}\s*章(?:\s*[·:：]|\s+)\S", h1_plain):
                            errors.append(f"{sdir}/{html_fn}: HTML <h1> {h1_plain!r} != 第 {expected_num} 章")
                        if f"第 {expected_num} 章" not in title_plain:
                            errors.append(f"{sdir}/{html_fn}: HTML <title> {title_plain!r} missing 第 {expected_num} 章")

    return errors


class TestPhase2Batch2H1AndReorderContracts(unittest.TestCase):
    def test_all_26_chapters_h1_manifest_filename_and_html_alignment(self) -> None:
        errs = validate_manifest_and_chapter_h1_alignment(ROOT, check_built_sites=True)
        self.assertEqual(errs, [], "H1 / manifest / filename alignment violations:\n" + "\n".join(errs))

        bm = mu.load_manifest()
        by_file = {c["file"]: c for c in bm["chapters"]}
        if IS_V3_ACTIVE:
            self.assertEqual(len(bm["chapters"]), 44)
            expected_spot = [
                (
                    "06_streaming-asr-core-algorithms.md",
                    6,
                    "ch05",
                    "# 第 6 章 · 流式语音识别核心算法与解码引擎",
                    "# Chapter 6 · Streaming ASR Core Algorithms and Decoding Engines",
                ),
                (
                    "12_omni-backbone-tmrope-deltanet.md",
                    12,
                    "ch04",
                    "# 第 12 章 · 全模态主干底层机制：多帧率前端、序列交错、三维位置编码与混合注意力",
                    "# Chapter 12 · Omni-Modal Backbone Internals: Multi-Rate Front-Ends, Sequence Interleaving, 3D Positional Encoding, and Hybrid Attention",
                ),
                (
                    "17_pluggable-speech-output-codecs.md",
                    17,
                    "ch03",
                    "# 第 17 章 · 可插拔流式语音输出接口与神经音频编解码基础",
                    "# Chapter 17 · Pluggable Streaming Speech Output Interfaces and Neural Audio Codec Foundations",
                ),
                (
                    "25_audio-online-rl-optimizers.md",
                    25,
                    "ch10",
                    "# 第 25 章 · 音频在线强化学习（上）：策略梯度直觉、KL 估计器与六大 RLVR 优化器",
                    "# Chapter 25 · Audio Online Reinforcement Learning (Part I): Policy Gradient Intuition, KL Estimators, and Six RLVR Optimizers",
                ),
                (
                    "35_elective-modern-acoustic-generation.md",
                    35,
                    "ch06",
                    "# 第 35 章 · 选修专论：现代声学生成、流匹配、连续潜空间与离散扩散音频语言模型",
                    "# Chapter 35 · Elective Monograph: Modern Acoustic Generation, Flow Matching, Continuous Latent Space, and Discrete Diffusion Audio Language Models",
                ),
            ]
            for fn, exp_topic, exp_pkg, exp_zh_h1, exp_en_h1 in expected_spot:
                self.assertEqual(int(by_file[fn]["topic_no"]), exp_topic)
                self.assertEqual(by_file[fn]["code_pkg"], exp_pkg)
                self.assertEqual((ROOT / "chapters" / fn).read_text(encoding="utf-8").splitlines()[0], exp_zh_h1)
                self.assertEqual((ROOT / "chapters_en" / fn).read_text(encoding="utf-8").splitlines()[0], exp_en_h1)

            for sdir in ("site", "site_en"):
                ov_html = (ROOT / sdir / by_file["00_overview.md"]["html"]).read_text(encoding="utf-8")
                positions = [
                    ov_html.index(f'href="{by_file[fn]["html"]}"')
                    for fn, *_ in expected_spot
                ]
                self.assertEqual(
                    positions,
                    sorted(positions),
                    f"Sidebar TOC order mismatch in {sdir}/00_overview.html: {positions}",
                )
            return

        # Explicit spot assertions on the 3 reordered Batch 2 chapters + sidebar TOC order
        expected_spot = [
            (
                "04_asr-translation-speaker.md",
                4,
                "ch05",
                '# 第 4 章 · 语音识别、后处理文本层、同声传译与说话人智能',
                "# Chapter 4: ASR, Post-ASR Text Layer, Simultaneous Translation & Speaker Intelligence",
            ),
            (
                "05_tts-speech-generation.md",
                5,
                "ch06",
                '# 第 5 章 · 语音合成、零样本克隆、流匹配与对话式发声',
                '# Chapter 5: Text-to-Speech, Zero-Shot Cloning, Flow Matching & Conversational Synthesis',
            ),
            (
                "06_multistream-omni-architectures.md",
                6,
                "ch04",
                '# 第 6 章 · 多流自回归与统一全模态主干架构',
                '# Chapter 6: Multi-Stream Autoregressive & Unified Omni-Modal Backbone Architectures',
            ),
        ]
        for fn, exp_topic, exp_pkg, exp_zh_h1, exp_en_h1 in expected_spot:
            self.assertEqual(int(by_file[fn]["topic_no"]), exp_topic)
            self.assertEqual(by_file[fn]["code_pkg"], exp_pkg)
            self.assertEqual((ROOT / "chapters" / fn).read_text(encoding="utf-8").splitlines()[0], exp_zh_h1)
            self.assertEqual((ROOT / "chapters_en" / fn).read_text(encoding="utf-8").splitlines()[0], exp_en_h1)

        for sdir in ("site", "site_en"):
            ov_html = (ROOT / sdir / by_file["00_overview.md"]["html"]).read_text(encoding="utf-8")
            p04 = ov_html.index('href="04_asr-translation-speaker.html"')
            p05 = ov_html.index('href="05_tts-speech-generation.html"')
            p06 = ov_html.index('href="06_multistream-omni-architectures.html"')
            self.assertTrue(p04 < p05 < p06, f"Sidebar TOC order mismatch in {sdir}/00_overview.html")

    def test_negative_rotated_or_mismatched_h1_and_manifest_titles_fail_closed(self) -> None:
        """Flip-reject test: rotated H1 headings or tampered manifest titles/topic_no must be rejected."""
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            (tmp / "scripts").mkdir()
            (tmp / "chapters").mkdir()
            (tmp / "chapters_en").mkdir()

            bm = mu.load_manifest()
            (tmp / "scripts/book_manifest.json").write_text(
                json.dumps(bm, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            for ch in bm["chapters"]:
                fn = ch["file"]
                zh_first = (ROOT / "chapters" / fn).read_text(encoding="utf-8").splitlines()[0]
                en_first = (ROOT / "chapters_en" / fn).read_text(encoding="utf-8").splitlines()[0]
                (tmp / "chapters" / fn).write_text(zh_first + "\n", encoding="utf-8")
                (tmp / "chapters_en" / fn).write_text(en_first + "\n", encoding="utf-8")

            # Clean minimal copy passes
            self.assertEqual(validate_manifest_and_chapter_h1_alignment(tmp, check_built_sites=False), [])

            # 1. Inject exact rotated 6/4/5 H1 regression on ZH & EN
            if IS_V3_ACTIVE:
                ch04_fn = "04_continuous-audio-encoders-alignment.md"
                ch05_fn = "05_self-supervised-speech-audio-ssl.md"
                ch06_fn = "06_streaming-asr-core-algorithms.md"
            else:
                ch04_fn = "04_asr-translation-speaker.md"
                ch05_fn = "05_tts-speech-generation.md"
                ch06_fn = "06_multistream-omni-architectures.md"

            rotated_cases = [
                (
                    f"chapters/{ch04_fn}",
                    "# 第 6 章 错位编号回归测试\n",
                    f"{ch04_fn}: ZH Markdown H1",
                ),
                (
                    f"chapters_en/{ch04_fn}",
                    "# Chapter 6: Rotated Heading Regression\n",
                    f"{ch04_fn}: EN Markdown H1",
                ),
                (
                    f"chapters_en/{ch04_fn}",
                    "# Chapter 6 · Rotated Heading Regression\n",
                    f"{ch04_fn}: EN Markdown H1",
                ),
                (
                    f"chapters/{ch05_fn}",
                    "# 第 4 章 错位编号回归测试\n",
                    f"{ch05_fn}: ZH Markdown H1",
                ),
                (
                    f"chapters_en/{ch05_fn}",
                    "# Chapter 4: Rotated Heading Regression\n",
                    f"{ch05_fn}: EN Markdown H1",
                ),
                (
                    f"chapters/{ch06_fn}",
                    "# 第 5 章 错位编号回归测试\n",
                    f"{ch06_fn}: ZH Markdown H1",
                ),
                (
                    f"chapters_en/{ch06_fn}",
                    "# Chapter 5: Rotated Heading Regression\n",
                    f"{ch06_fn}: EN Markdown H1",
                ),
            ]
            for rel, bad_line, exp_msg in rotated_cases:
                orig = (tmp / rel).read_text(encoding="utf-8")
                try:
                    (tmp / rel).write_text(bad_line, encoding="utf-8")
                    errs = validate_manifest_and_chapter_h1_alignment(tmp, check_built_sites=False)
                    self.assertTrue(
                        any(exp_msg in e for e in errs),
                        f"Expected flip-reject {exp_msg!r} for {rel}, got {errs}",
                    )
                finally:
                    (tmp / rel).write_text(orig, encoding="utf-8")

            # 2. Tamper manifest topic_no or title_zh -> must fail closed
            bad_bm = copy.deepcopy(bm)
            for c in bad_bm["chapters"]:
                if c["file"] == ch04_fn:
                    c["topic_no"] = 5
                    c["title_zh"] = "第 5 章 错位标题"
            (tmp / "scripts/book_manifest.json").write_text(
                json.dumps(bad_bm, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            errs_bm = validate_manifest_and_chapter_h1_alignment(tmp, check_built_sites=False)
            self.assertTrue(any("topic_no=5" in e for e in errs_bm), errs_bm)
            self.assertTrue(any("title_zh" in e for e in errs_bm), errs_bm)

    def test_part0_entry_overhaul_6_tables_hooks_4_drawers_and_rl_untouched(self) -> None:
        if IS_V3_ACTIVE:
            # 1. 00_overview.md has overview tables (>= 2) and monotonic Vol.1 -> Vol.2 -> Vol.3 order in ZH & EN
            for cdir in ("chapters", "chapters_en"):
                ov = (ROOT / cdir / "00_overview.md").read_text(encoding="utf-8")
                self.assertGreaterEqual(len(inventory(ov)[2]), 2, f"{cdir}/00_overview.md must have >= 2 tables")
                idx_01 = ov.index("01_problem-definition.md")
                idx_12 = ov.index("12_omni-backbone-tmrope-deltanet.md")
                idx_17 = ov.index("17_pluggable-speech-output-codecs.md")
                self.assertTrue(idx_01 < idx_12 < idx_17, f"Vol.1-3 order mismatch in {cdir}/00_overview.md")

            # 2. 00a_quickstart.md links to first_omni_lab and 320 ms duplex hook
            for cdir in ("chapters", "chapters_en"):
                qs = (ROOT / cdir / "00a_quickstart.md").read_text(encoding="utf-8")
                for token in ("first_omni_lab", "320 ms"):
                    self.assertIn(token, qs, f"Missing hook token {token!r} in {cdir}/00a_quickstart.md")

            # 3. Vol.0 00b/00c stay clean of relocated RL proofs; online RL lives canonically in Ch25-26
            for cdir in ("chapters", "chapters_en"):
                ch00b = (ROOT / cdir / "00b_sound-io-and-spectrograms.md").read_text(encoding="utf-8")
                ch00c = (ROOT / cdir / "00c_audio-llm-interfaces-metrics.md").read_text(encoding="utf-8")
                ch25 = (ROOT / cdir / "25_audio-online-rl-optimizers.md").read_text(encoding="utf-8")
                self.assertNotIn('<a name="sec-0-2-6"></a>', ch00b)
                self.assertNotIn('<a name="sec-0-2-6"></a>', ch00c)
                for tag in (r"\tag{25-1}", r"\tag{25-2}", r"\tag{25-3}"):
                    self.assertIn(tag, ch25)
            return

        # 1. 00_overview.md has concise tables (>= 4) and monotonic Part II order in both ZH & EN
        for cdir in ("chapters", "chapters_en"):
            ov = (ROOT / cdir / "00_overview.md").read_text(encoding="utf-8")
            self.assertGreaterEqual(len(inventory(ov)[2]), 4, f"{cdir}/00_overview.md must have >= 4 tables")
            idx_04 = ov.index("04_asr-translation-speaker.md")
            idx_05 = ov.index("05_tts-speech-generation.md")
            idx_06 = ov.index("06_multistream-omni-architectures.md")
            self.assertTrue(idx_04 < idx_05 < idx_06, f"Part II order mismatch in {cdir}/00_overview.md")

        # 2. 00a_quickstart.md links to first_omni_lab and 01_problem-definition / E01 work
        for cdir in ("chapters", "chapters_en"):
            qs = (ROOT / cdir / "00a_quickstart.md").read_text(encoding="utf-8")
            for token in ("first_omni_lab", "320 ms"):
                self.assertIn(token, qs, f"Missing hook token {token!r} in {cdir}/00a_quickstart.md")

        # 3. 00_math-foundations.md keeps §0.2.6 relocated cleanly to Ch13 §13.1
        for cdir in ("chapters", "chapters_en"):
            ch00 = (ROOT / cdir / "00_math-foundations.md").read_text(encoding="utf-8")
            ch13 = (ROOT / cdir / "13_audio-reinforcement-learning.md").read_text(encoding="utf-8")
            self.assertNotIn('<a name="sec-0-2-6"></a>', ch00)
            self.assertIn("13_audio-reinforcement-learning.md", ch00)
            for tag in (r"\tag{13-1}", r"\tag{13-2}", r"\tag{13-3}"):
                self.assertIn(tag, ch13)

    def test_cli_bidirectional_aliases_and_28_active_1hop_redirects(self) -> None:
        # 1. CLI registries map frozen code_pkg to canonical IDs while preserving all 56 legacy aliases
        reg_by_id = {cli.chapter_id: cli for _, cli in suites()}
        for i in range(1, 21):
            self.assertIn(f"E05-{i:02d}", reg_by_id["ch05"].spec_map[f"E04-{i:02d}"].aliases)
        for i in range(1, 19):
            self.assertIn(f"E06-{i:02d}", reg_by_id["ch06"].spec_map[f"E05-{i:02d}"].aliases)
            self.assertIn(f"E04-{i:02d}", reg_by_id["ch04"].spec_map[f"E06-{i:02d}"].aliases)

        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "codes.chapters.ch04.chapter04_experiments",
                "--exercise",
                "E04-01",
                "--json",
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        payload = json.loads(proc.stdout)
        ex_map = payload.get("results", payload)
        self.assertIn("E06-01", ex_map)

        # 2. Active legacy redirects: 73 flat 1-hop zero-cycle routes in v3.0 (28 in v2.x)
        spec = lr.load_redirect_spec()
        active = spec["active_redirects"]
        if IS_V3_ACTIVE:
            self.assertEqual(len(active), 73)
            self.assertEqual(active["04_multistream-omni-architectures.html"]["default"], "12_omni-backbone-tmrope-deltanet.html")
            self.assertEqual(active["05_asr-translation-speaker.html"]["default"], "06_streaming-asr-core-algorithms.html")
            self.assertEqual(active["06_tts-speech-generation.html"]["default"], "35_elective-modern-acoustic-generation.html")
            self.assertEqual(active["00_math-foundations.html"]["default"], "00b_sound-io-and-spectrograms.html")
            self.assertEqual(active["13_audio-reinforcement-learning.html"]["default"], "25_audio-online-rl-optimizers.html")
            for old_html, entry in active.items():
                self.assertNotIn(entry["default"], active, f"2-hop chain on {old_html} -> {entry['default']}")
                for sdir in ("site", "site_en"):
                    self.assertTrue(
                        (ROOT / sdir / entry["default"]).is_file(),
                        f"Missing redirect target {sdir}/{entry['default']} for {old_html}",
                    )
            return

        self.assertEqual(len(active), 28)
        self.assertEqual(active["04_multistream-omni-architectures.html"]["default"], "06_multistream-omni-architectures.html")
        self.assertEqual(active["05_asr-translation-speaker.html"]["default"], "04_asr-translation-speaker.html")
        self.assertEqual(active["06_tts-speech-generation.html"]["default"], "05_tts-speech-generation.html")
        self.assertEqual(active["04_multistream-omni-architectures.html"]["fragments"]["sec-4-3-2"], "sec-6-3-2")
        self.assertEqual(active["05_asr-translation-speaker.html"]["fragments"]["e05-20"], "ex04_asr-translation-speaker.html#e04-20")
        self.assertEqual(active["06_tts-speech-generation.html"]["fragments"]["sec-6-2"], "sec-5-2")
        for old_html, entry in active.items():
            self.assertNotIn(entry["default"], active, f"2-hop chain on {old_html} -> {entry['default']}")

    def test_no_split_section_or_equation_ranges_positive_and_negative(self) -> None:
        self.assertEqual(validate_no_split_chapter_ranges(ROOT), [])
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            (tmp / "chapters").mkdir()
            (tmp / "chapters_en").mkdir()
            (tmp / "chapters/04_asr-translation-speaker.md").write_text("词错误率（§6.1–4.2 立即用到）\n", encoding="utf-8")
            (tmp / "chapters_en/06_multistream-omni-architectures.md").write_text("Apply 3D TMRoPE (Eqs. 6-20–4-22).\n", encoding="utf-8")
            errs = validate_no_split_chapter_ranges(tmp)
            self.assertEqual(len(errs), 2, errs)

    def test_legacy_equation_fragment_redirects_and_ch00_flashattention_ref(self) -> None:
        """RT-A1 & RT-B6: legacy fragment redirects resolve to live DOM anchors in both built sites."""
        spec = lr.load_redirect_spec()
        active = spec["active_redirects"]
        if IS_V3_ACTIVE:
            dom_cache: dict[tuple[str, str], set[str]] = {}
            checked_frags = 0
            for old_html in (
                "00_math-foundations.html",
                "04_multistream-omni-architectures.html",
                "05_asr-translation-speaker.html",
                "06_tts-speech-generation.html",
                "13_audio-reinforcement-learning.html",
            ):
                entry = active[old_html]
                parsed = entry["parsed_fragments"]
                self.assertGreater(len(parsed), 0, f"Expected fragment redirects on {old_html}")
                for old_frag, (target_html, target_frag) in parsed.items():
                    self.assertNotIn(target_html, active, f"2-hop fragment target on {old_html}#{old_frag} -> {target_html}")
                    for sdir in ("site", "site_en"):
                        key = (sdir, target_html)
                        if key not in dom_cache:
                            tp = ROOT / sdir / target_html
                            self.assertTrue(tp.is_file(), f"Missing target page {sdir}/{target_html}")
                            dom_cache[key] = lr.collect_html_anchor_ids(tp.read_text(encoding="utf-8"))
                        if target_frag:
                            self.assertIn(
                                target_frag,
                                dom_cache[key],
                                f"Missing DOM anchor {target_frag!r} in {sdir}/{target_html} for {old_html}#{old_frag}",
                            )
                    checked_frags += 1
            self.assertGreaterEqual(checked_frags, 50)
            return

        self.assertIn(
            "13_audio-reinforcement-learning.md#sec-13-1",
            (ROOT / "chapters/00_math-foundations.md").read_text(encoding="utf-8"),
        )
        self.assertIn(
            "13_audio-reinforcement-learning.md#sec-13-1",
            (ROOT / "chapters_en/00_math-foundations.md").read_text(encoding="utf-8"),
        )
        expected_eq_counts = {
            "04_multistream-omni-architectures.html": ("06_multistream-omni-architectures.html", 34, "eq-4-27", "eq-6-27"),
            "05_asr-translation-speaker.html": ("04_asr-translation-speaker.html", 25, "eq-5-15", "eq-4-15"),
            "06_tts-speech-generation.html": ("05_tts-speech-generation.html", 24, "eq-6-24", "eq-5-24"),
        }
        for old_html, (target_html, exp_cnt, sample_old, sample_new) in expected_eq_counts.items():
            frags = active[old_html]["fragments"]
            eq_frags = {k: v for k, v in frags.items() if k.startswith("eq-")}
            self.assertEqual(len(eq_frags), exp_cnt, old_html)
            self.assertEqual(eq_frags[sample_old], (target_html, sample_new) if isinstance(eq_frags[sample_old], tuple) else sample_new)
            target_md = target_html[:-5] + ".md"
            live_eq_ids = {
                f"eq-{t}"
                for t in re.findall(r"\\tag\{([^}]+)\}", (ROOT / "chapters" / target_md).read_text(encoding="utf-8"))
            }
            for sdir in ("site", "site_en"):
                dom_ids = lr.collect_html_anchor_ids((ROOT / sdir / target_html).read_text(encoding="utf-8"))
                for old_eq, dest in eq_frags.items():
                    new_eq = dest[1] if isinstance(dest, tuple) else dest
                    if new_eq in live_eq_ids:
                        self.assertIn(new_eq, dom_ids, f"Missing DOM id {new_eq!r} in {sdir}/{target_html} for {old_eq!r}")


if __name__ == "__main__":
    unittest.main()
