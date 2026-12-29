"""Phase 1A regression tests (ISS-P1-01, 03, 05, 07, 15, 16; ISS-P2-07 & audit guards).

Cross-platform (Windows/macOS/Linux) UTF-8 safe unittest suite automatically
discovered by `python -m unittest discover -s tests`.
"""

from __future__ import annotations

import importlib.util
import math
import os
import re
import stat
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from codes.chapters.ch00 import first_omni_lab
from scripts import build_markdown_helpers as md_helpers
from scripts import build_site
from scripts import manifest_utils as mu
from scripts import portable_figure_report_checks as pfrc
from scripts import stage_pages
from scripts import sync_glossary

IS_V3_ACTIVE = mu.is_v3_active()

CJK_FULLWIDTH_RE = sync_glossary.CJK_FULLWIDTH_RE
MD_LINK_RE = re.compile(r"\[[^\]]+\]\(([^)\s]+)\)")
ANCHOR_TARGET_RE = re.compile(r'<a\s+(?:name|id)=["\']([^"\']+)["\']', re.IGNORECASE)
OL_SPLIT_RE = re.compile(r'<ol\s+start=["\']?(?:[2-9]|\d{2,})["\']?\s*>', re.IGNORECASE)
MANGLED_FENCE_RE = re.compile(r"<p>\s*<code>\s*```", re.IGNORECASE)

EXPECTED_QUICKSTART_KEYS = {
    "sample_rate",
    "n_samples",
    "mel_shape",
    "frames_25hz_shape",
    "rvq_rows",
    "cascaded_ms",
    "duplex_ms",
    "total_cascaded_ms",
    "total_duplex_ms",
    "speedup",
}


def _read_utf8(rel_path: str) -> str:
    return (ROOT / rel_path).read_text(encoding="utf-8")


def _load_module(name: str, rel_path: str):
    path = ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module {name} from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestPhase1AEntryPromises(unittest.TestCase):
    """Test Group 1: ISS-P1-01 — zero outdated Ch0 scope claims across the repository."""

    EXPLICIT_HTML_AND_ENTRY_FILES = (
        "README.md",
        "README_EN.md",
        "scripts/course_home/index.html",
        "scripts/course_home_en/index.html",
        "assets/readme/course-intro.html",
        "assets/readme/course-intro-en.html",
        "assets/readme/lab/lab03_flow_matching_ode.html",
    )

    FORBIDDEN_CH0_PATTERNS = (
        re.compile(
            r"(?i)(?:第\s*0\s*章|ch(?:apter)?\.?\s*0\b)[^\n]{0,36}"
            r"(?:四级数学阶梯|四关卡数学|4-gate\s+math|four-gate\s+math)"
        ),
        re.compile(r"(?i)\b00\s+(?:四级数学|4-gate\s+math)"),
        re.compile(
            r"(?i)(?:第\s*0\s*章线性补齐[^\n。]{0,60}(?:量化与流匹配|流匹配)|"
            r"chapter\s*0\b\s+climbs\s+a\s+linear\s+four-gate)"
        ),
        re.compile(
            r"(?i)(?:第\s*0\s*章的[^\n，；。]{0,50}(?:OT-CFM|连续流匹配)|"
            r"chapter\s*0(?:'s)?\s+(?:continuous\s+flow\s+matching|[^\n;.]{0,70}and\s+OT-CFM))"
        ),
        re.compile(r"(?i)(?:与第\s*0/6/8\s*章符号一致|consistent\s+with\s+ch\s*0\b)"),
    )

    def _iter_scan_files(self) -> list[str]:
        rels = set(self.EXPLICIT_HTML_AND_ENTRY_FILES)
        for folder in ("chapters", "chapters_en", "docs"):
            for md_path in sorted((ROOT / folder).glob("*.md")):
                rels.add(md_path.relative_to(ROOT).as_posix())
        return sorted(rels)

    def test_no_outdated_chapter_0_promises_repo_wide(self) -> None:
        violations: list[str] = []
        for rel in self._iter_scan_files():
            for lineno, line in enumerate(_read_utf8(rel).splitlines(), start=1):
                for pattern in self.FORBIDDEN_CH0_PATTERNS:
                    match = pattern.search(line)
                    if match:
                        violations.append(f"{rel}:{lineno}: {match.group(0)}")
        self.assertEqual(
            violations,
            [],
            "Outdated Chapter 0 teaching promises found:\n" + "\n".join(violations),
        )

    def test_readme_ch3_to_6_enum_order_and_ch13_ch16_sec_6_2_links(self) -> None:
        readme_zh = _read_utf8("README.md")
        if IS_V3_ACTIVE:
            for token in ("Vol.0", "Vol.1", "Vol.5", "Vol.6", "Vol.8", "PDF_MANIFEST.json"):
                self.assertIn(token, readme_zh, f"Missing v3 token {token!r} in README.md")
            for rel in (
                "chapters/35_elective-modern-acoustic-generation.md",
                "chapters_en/35_elective-modern-acoustic-generation.md",
            ):
                txt = _read_utf8(rel)
                self.assertIn("17_pluggable-speech-output-codecs.md", txt, rel)
                self.assertIn("OT-CFM", txt, rel)
            for rel in (
                "chapters/22_streaming-serving-quant-rollback.md",
                "chapters_en/22_streaming-serving-quant-rollback.md",
            ):
                txt = _read_utf8(rel)
                self.assertIn("21_voice-agents-frameworks-edge-cases.md", txt, rel)
                self.assertIn("04_serving_edge_and_voice_agents.md", txt, rel)
            return

        self.assertIn("（量化、CTC、流匹配与延迟模式）", readme_zh)
        # Ch17 (Continuous/Diffusion) links back to Ch05 OT-CFM; Ch14 links to Ch12/Ch13 & HB-04
        for rel in (
            "chapters/17_continuous-and-diffusion-audio-lm.md",
            "chapters_en/17_continuous-and-diffusion-audio-lm.md",
        ):
            self.assertIn("05_tts-speech-generation.md", _read_utf8(rel), rel)
        for rel in (
            "chapters/14_streaming-serving-edge.md",
            "chapters_en/14_streaming-serving-edge.md",
        ):
            header = "\n".join(_read_utf8(rel).splitlines()[:30])
            self.assertIn("12_multimodal-sft-and-preference.md", header, rel)
            self.assertIn("13_audio-reinforcement-learning.md", header, rel)


class TestPhase1AGlossaryAndAnchors(unittest.TestCase):
    """Test Group 2: ISS-P1-05, ISS-P1-07, ISS-P2-07 & SSOT tamper resistance."""

    def test_ch01_625x_same_clause_names_100hz_mel(self) -> None:
        # If 625x appears in Ch01 it must explicitly name 100 Hz Mel in the same clause;
        # in v2.0 Ch01 uses the 6,000x rate-mismatch framing (24 kHz PCM vs ~4 Hz text).
        for rel, subject_re in (
            ("chapters/01_problem-definition.md", r"100\s*Hz\s*(?:梅尔谱|Mel)"),
            ("chapters_en/01_problem-definition.md", r"100\s*Hz\s*Mel"),
        ):
            text = _read_utf8(rel)
            clauses = re.split(r"[；;。\n]", text)
            clauses_with_625 = [c for c in clauses if re.search(r"625\\times|625×", c)]
            for clause in clauses_with_625:
                self.assertRegex(
                    clause,
                    subject_re,
                    f"625x clause in {rel} must explicitly name the 100 Hz Mel subject within the same clause: {clause!r}",
                )
            if not clauses_with_625:
                self.assertRegex(text, r"6,000(?:\\times|×|x)", f"Expected 6,000x rate-mismatch framing in {rel}")

    def test_rho_txt_two_tiers_and_d_hop_symbol(self) -> None:
        glossary = _read_utf8("docs/glossary.md")
        zh_020 = re.search(r"(?m)^\|\s*`020`\s*\|.*$", glossary)
        en_020 = re.search(r"(?m)^\|\s*`#020`\s*\|.*$", glossary)
        self.assertIsNotNone(zh_020)
        self.assertIsNotNone(en_020)
        self.assertIn("$D_{\\mathrm{hop}}$", zh_020.group(0))
        self.assertIn("$D_{\\mathrm{hop}}$", en_020.group(0))

        zh_083 = re.search(r"(?m)^\|\s*`083`\s*\|.*$", glossary)
        en_083 = re.search(r"(?m)^\|\s*`#083`\s*\|.*$", glossary)
        self.assertIsNotNone(zh_083)
        self.assertIsNotNone(en_083)
        self.assertRegex(zh_083.group(0), r"15%～30%|15–30%")
        self.assertRegex(zh_083.group(0), r"约\s*`?50%`?|~50%")
        self.assertRegex(en_083.group(0), r"15–30%|15-30%")
        self.assertRegex(en_083.group(0), r"~50%")

        from scripts.manifest_utils import chapter_by_id, chapter_section_prefix, load_manifest
        app_a = chapter_by_id("appendix_a", load_manifest())
        app_a_file = app_a["file"]
        app_a_sec = chapter_section_prefix(app_a)
        for rel in (f"chapters/{app_a_file}", f"chapters_en/{app_a_file}"):
            text = _read_utf8(rel)
            m3 = re.search(rf'<a\s+(?:name|id)=["\']sec-{app_a_sec}-3["\']\s*>\s*</a>', text)
            m4 = re.search(rf'<a\s+(?:name|id)=["\']sec-{app_a_sec}-4["\']\s*>\s*</a>', text)
            self.assertIsNotNone(m3, f"{rel} missing sec-{app_a_sec}-3 anchor")
            self.assertIsNotNone(m4, f"{rel} missing sec-{app_a_sec}-4 anchor")
            if IS_V3_ACTIVE:
                self.assertIn("schema/symbols_ssot.json", text, f"{rel} missing symbols_ssot.json link")
                self.assertIn("docs/glossary.md", text, f"{rel} missing docs/glossary.md single-source link")
                self.assertIn("glossary.html", text, f"{rel} missing glossary.html link")
            else:
                sec_20_1_to_2 = text[: m3.start()]
                sec_20_3 = text[m3.start() : m4.start()]
                # v2.0 Appendix A §21.1.3 holds the compact 15%–50% replay band and §21.3 delegates 151 terms to docs/glossary.md
                self.assertRegex(sec_20_1_to_2, r"15%–50%|15%～30%|15–30%", f"{rel} §{app_a_sec}.1.3 missing replay tier")
                self.assertIn("docs/glossary.md", sec_20_3, f"{rel} §{app_a_sec}.3 missing docs/glossary.md single-source link")
                self.assertIn("glossary.html", sec_20_3, f"{rel} §{app_a_sec}.3 missing glossary.html link")

    def test_sync_glossary_check_and_negative_tamper_detection(self) -> None:
        from scripts.manifest_utils import chapter_by_id, load_manifest
        app_a_file = chapter_by_id("appendix_a", load_manifest())["file"]
        proc = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "sync_glossary.py"), "--check"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=30,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"sync_glossary.py --check failed (exit {proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )

        glossary = _read_utf8("docs/glossary.md")
        ch20_zh = _read_utf8(f"chapters/{app_a_file}")
        ch20_en = _read_utf8(f"chapters_en/{app_a_file}")

        # Baseline clean invariants
        self.assertEqual(sync_glossary.validate_invariants(ROOT, glossary, ch20_zh, ch20_en), [])

        # Negative 1: Tamper ZH row #042 English term -> must fail SSOT check
        tampered_zh_042 = glossary.replace(
            "Split Residual Vector Quantization (Split-RVQ)",
            "Tampered Split RVQ Name",
            1,
        )
        errs_1 = sync_glossary.validate_invariants(ROOT, tampered_zh_042, ch20_zh, ch20_en)
        self.assertTrue(any("#042" in e for e in errs_1), f"Expected #042 drift error, got {errs_1}")

        # Negative 2: Inject fullwidth comma inside ## English -> must fail CJK_FULLWIDTH_RE
        split_match = re.search(r"(?m)^##\s+English\s*$", glossary)
        self.assertIsNotNone(split_match)
        en_fullwidth = glossary[: split_match.end()] + "\nFullwidth，comma\n" + glossary[split_match.end() :]
        errs_2 = sync_glossary.validate_invariants(ROOT, en_fullwidth, ch20_zh, ch20_en)
        self.assertTrue(any("CJK/fullwidth" in e for e in errs_2), f"Expected fullwidth error, got {errs_2}")

        # Negative 3: Remove single-source entry link in Appendix A EN §21.3 -> must fail
        tampered_ch20_en = ch20_en.replace("glossary.html", "missing-glossary.html")
        errs_3 = sync_glossary.validate_invariants(ROOT, glossary, ch20_zh, tampered_ch20_en)
        self.assertTrue(
            any("glossary.html" in e for e in errs_3),
            f"Expected missing glossary.html link error in EN Appendix A, got {errs_3}",
        )

        # Negative 4: Remove docs/glossary.md single-source link in Appendix A ZH §21.3 -> must fail
        tampered_zh_docs_link = ch20_zh.replace("../docs/glossary.md", "../docs/missing.md")
        errs_4 = sync_glossary.validate_invariants(ROOT, glossary, tampered_zh_docs_link, ch20_en)
        self.assertTrue(
            any("glossary.md" in e for e in errs_4),
            f"Expected missing docs/glossary.md link error, got {errs_4}",
        )

        # Negative 5: Remove single-source entry link in Appendix A ZH §21.3 -> must fail
        tampered_zh_links = ch20_zh.replace("../site/glossary.html", "../site/missing.html")
        errs_6 = sync_glossary.validate_invariants(ROOT, glossary, tampered_zh_links, ch20_en)
        self.assertTrue(
            any("../site/glossary.html" in e for e in errs_6),
            f"Expected missing ../site/glossary.html link error, got {errs_6}",
        )

        # Negative 6: Real CLI `--check --root <tmp>` must return non-zero on glossary or Appendix A link tamper,
        # and default sync mode (without --check) must remain idempotent.
        manifest_text = _read_utf8("scripts/book_manifest.json")
        with tempfile.TemporaryDirectory(prefix="omni-glossary-ssot-") as tmp:
            tmp_root = Path(tmp)
            for rel, content in (
                ("scripts/book_manifest.json", manifest_text),
                ("docs/glossary.md", glossary),
                (f"chapters/{app_a_file}", ch20_zh),
                (f"chapters_en/{app_a_file}", ch20_en),
            ):
                dst = tmp_root / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_text(content, encoding="utf-8")

            # 6a: Default sync mode without --check keeps Appendix A intact and passes --check
            sync_proc = subprocess.run(
                [sys.executable, str(ROOT / "scripts" / "sync_glossary.py"), "--root", str(tmp_root)],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=30,
            )
            self.assertEqual(sync_proc.returncode, 0, f"Default sync failed:\n{sync_proc.stderr}")
            synced_zh = (tmp_root / "chapters" / app_a_file).read_text(encoding="utf-8")
            self.assertEqual(synced_zh, ch20_zh, "Default sync mode must not alter clean Appendix A")

            # 6b: CLI --check fails non-zero when docs/glossary.md ZH definition anchor is tampered
            (tmp_root / "docs" / "glossary.md").write_text(
                glossary.replace("持续预训练或重音频 LoRA 约 `50%`", "持续预训练或重音频 LoRA 约 `80%`", 1),
                encoding="utf-8",
            )
            tamper_g_proc = subprocess.run(
                [sys.executable, str(ROOT / "scripts" / "sync_glossary.py"), "--check", "--root", str(tmp_root)],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=30,
            )
            self.assertNotEqual(tamper_g_proc.returncode, 0, "CLI --check must fail when docs/glossary.md is tampered")
            self.assertIn("#083", tamper_g_proc.stderr)

            # Restore glossary and tamper Appendix A ZH single-source link instead
            (tmp_root / "docs" / "glossary.md").write_text(glossary, encoding="utf-8")
            (tmp_root / "chapters" / app_a_file).write_text(tampered_zh_links, encoding="utf-8")
            tamper_a_proc = subprocess.run(
                [sys.executable, str(ROOT / "scripts" / "sync_glossary.py"), "--check", "--root", str(tmp_root)],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=30,
            )
            self.assertNotEqual(tamper_a_proc.returncode, 0, "CLI --check must fail when Appendix A glossary link is tampered")
            self.assertIn("glossary.html", tamper_a_proc.stderr)

        rewritten = stage_pages.rewrite_guide_body(md_helpers.render_markdown(glossary))
        self.assertIn('<h2 id="english">English</h2>', rewritten)
        self.assertNotIn('href="../chapters/', rewritten)
        self.assertNotIn('href="../chapters_en/', rewritten)

    def test_appendix_20_and_22_anchors_resolve_and_split_ranges(self) -> None:
        from scripts.manifest_utils import chapter_by_id, chapter_section_prefix, load_manifest
        m = load_manifest()
        app_a = chapter_by_id("appendix_a", m)
        app_c = chapter_by_id("appendix_c", m)
        app_a_file, app_a_sec = app_a["file"], chapter_section_prefix(app_a)
        app_c_file, app_c_sec = app_c["file"], chapter_section_prefix(app_c)
        targets = (
            f"chapters/{app_a_file}",
            f"chapters_en/{app_a_file}",
            f"chapters/{app_c_file}",
            f"chapters_en/{app_c_file}",
        )
        anchor_map = {rel: set(ANCHOR_TARGET_RE.findall(_read_utf8(rel))) for rel in targets}

        for rel in (f"chapters/{app_a_file}", f"chapters_en/{app_a_file}"):
            self.assertIn(f"(#sec-{app_a_sec}-5)", "\n".join(_read_utf8(rel).splitlines()[:30]))
        for rel in (f"chapters/{app_c_file}", f"chapters_en/{app_c_file}"):
            if IS_V3_ACTIVE:
                for idx in range(1, 7):
                    self.assertIn(f"sec-c-{idx}", anchor_map[rel], f"{rel} missing Appendix C anchor sec-c-{idx}")
            else:
                top = "\n".join(_read_utf8(rel).splitlines()[:30])
                for sec in (f"(#sec-{app_c_sec}-4)", f"(#sec-{app_c_sec}-5)", f"(#sec-{app_c_sec}-7)"):
                    self.assertIn(sec, top)
                self.assertIn(f"sec-{app_c_sec}-6", anchor_map[rel])

        broken: list[str] = []
        for rel in targets:
            for raw_url in MD_LINK_RE.findall(_read_utf8(rel)):
                if raw_url.startswith("#") and raw_url[1:] and raw_url[1:] not in anchor_map[rel]:
                    broken.append(f"{rel} -> {raw_url}")

        for ch_dir in ("chapters", "chapters_en"):
            for md_path in sorted((ROOT / ch_dir).glob("*.md")):
                rel = md_path.relative_to(ROOT).as_posix()
                text = md_path.read_text(encoding="utf-8")
                for raw_url in MD_LINK_RE.findall(text):
                    if "#" not in raw_url or raw_url.startswith(("http://", "https://", "#")):
                        continue
                    target_part, frag = raw_url.split("#", 1)
                    if not target_part.endswith((app_a_file, app_c_file)):
                        continue
                    resolved = (md_path.parent / target_part).resolve().relative_to(ROOT.resolve()).as_posix()
                    if resolved in anchor_map and frag not in anchor_map[resolved]:
                        broken.append(f"{rel} -> {resolved}#{frag}")

        self.assertEqual(broken, [], "Unresolved Ch20/22 anchors:\n" + "\n".join(broken))


class TestPhase1AOrderedListRendering(unittest.TestCase):
    """Test Group 3: ISS-P1-03 — zero `<ol start="N>=2">` and clean list-nested fences across both sites."""

    def test_render_markdown_indented_fences_tables_and_column0_math(self) -> None:
        sample = (
            "1. First item\n"
            "\n"
            "   Continuation paragraph\n"
            "\n"
            "    ```text\n"
            "    span_root\n"
            "      ├─ child_a\n"
            "      └─ child_b\n"
            "    ```\n"
            "\n"
            "    | Col A | Col B |\n"
            "    | --- | --- |\n"
            "    | 1 | 2 |\n"
            "\n"
            "2. Second item\n"
            "\n"
            "$$E = mc^2$$\n"
            "\n"
            "```python\n"
            "1. not_a_list()\n"
            "   keep_indent = True\n"
            "```\n"
        )
        html = build_site.render_markdown(sample)
        self.assertIsNone(OL_SPLIT_RE.search(html), f"Unexpected <ol start>=2 in:\n{html}")
        self.assertIsNone(MANGLED_FENCE_RE.search(html), f"Mangled fence in:\n{html}")
        self.assertIn('<pre><code class="language-text">span_root', html)
        self.assertIn("<table>", html)
        self.assertIn("   keep_indent = True", html)
        # Column-0 display math after list item 2 must terminate the <ol>, not stay trapped inside <li>
        ol_end = html.index("</ol>")
        math_pos = html.index("$$E = mc^2$$")
        self.assertLess(ol_end, math_pos, f"Column-0 display math was swallowed inside <ol>:\n{html}")

    def test_zero_ol_start_ge_2_and_zero_mangled_fences_in_built_sites(self) -> None:
        ol_hits_by_site: dict[str, list[str]] = {"site": [], "site_en": []}
        fence_hits: list[str] = []
        for site_dir in ("site", "site_en"):
            base = ROOT / site_dir
            self.assertTrue(base.is_dir(), f"Expected built site directory: {base}")
            html_files = sorted(base.rglob("*.html"))
            self.assertGreaterEqual(len(html_files), 47)
            for html_file in html_files:
                content = html_file.read_text(encoding="utf-8")
                rel = html_file.relative_to(ROOT).as_posix()
                for m in OL_SPLIT_RE.finditer(content):
                    ol_hits_by_site[site_dir].append(f"{rel}: {m.group(0)}")
                if MANGLED_FENCE_RE.search(content):
                    fence_hits.append(rel)

        self.assertEqual(fence_hits, [], f"Found mangled code fences in: {fence_hits}")
        if IS_V3_ACTIVE:
            # In v3.0, anchor-separated core exercise prompts (`<a id="q-eXX-YY"></a>`) intentionally continue
            # numbered lists via `<ol start="N">`; enforce exact ZH/EN parity so no one-sided list corruption occurs.
            self.assertEqual(
                len(ol_hits_by_site["site"]),
                len(ol_hits_by_site["site_en"]),
                f"ZH/EN `<ol start>=2` count diverged: zh={len(ol_hits_by_site['site'])}, en={len(ol_hits_by_site['site_en'])}",
            )
            for site_dir in ("site", "site_en"):
                ex37 = _read_utf8(f"{site_dir}/ex37_elective-spatial-arrays-avatars-embodied.html")
                e09_span = ex37[ex37.index('id="e37-09"') : ex37.index('id="e37-10"')]
                self.assertNotIn("<pre><code>", e09_span, f"Unexpected <pre><code> leak in {site_dir} E37-09")
            return

        ol_hits = ol_hits_by_site["site"] + ol_hits_by_site["site_en"]
        # Verify built sites have zero mangled code fences; allow intentional continuation <ol start="2">
        # only where Markdown split lists remain bounded (<= 3 per site), and check E18-09 in ex18 workbook.
        self.assertLessEqual(len(ol_hits), 6, f"Excessive split ordered lists (`<ol start>=2`) in: {ol_hits}")

        # Verify Ch18 E18-09 Final Answer (in ex18 workbook under v2.0) has no accidental <pre><code> leak
        for site_dir in ("site", "site_en"):
            ex18_path = ROOT / site_dir / "ex18_spatial-array-enhancement-bridge.html"
            ch15 = _read_utf8(
                f"{site_dir}/ex18_spatial-array-enhancement-bridge.html"
                if ex18_path.is_file()
                else f"{site_dir}/18_spatial-array-enhancement-bridge.html"
            )
            e09_span = ch15[ch15.index('id="e18-09"') : ch15.index('id="e18-10"')]
            self.assertNotIn("<pre><code>", e09_span, f"Unexpected <pre><code> leak in {site_dir} E18-09")


class TestPhase1ACliAndLab03(unittest.TestCase):
    """Test Group 4: ISS-P1-15, ISS-P1-16 & fail-closed provenance security."""

    def _run_py(self, script_rel: str, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(ROOT / script_rel), *args],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=30,
        )

    def test_quickstart_demo_help_and_contract(self) -> None:
        for flag in ("--help", "-h"):
            t0 = time.perf_counter()
            proc = self._run_py("codes/chapters/ch00/quickstart_demo.py", flag)
            elapsed = time.perf_counter() - t0
            self.assertEqual(proc.returncode, 0, f"quickstart_demo.py {flag} failed: {proc.stderr}")
            self.assertNotIn("Traceback", proc.stdout + proc.stderr)
            self.assertLess(elapsed, 0.5, f"quickstart_demo.py {flag} took {elapsed:.3f}s")

        bad = self._run_py("codes/chapters/ch00/quickstart_demo.py", "--invalid-flag")
        self.assertEqual(bad.returncode, 2)
        self.assertNotIn("Traceback", bad.stdout + bad.stderr)

        mod = _load_module("quickstart_demo", "codes/chapters/ch00/quickstart_demo.py")
        result = mod.run_quickstart()
        self.assertIsInstance(result, dict)
        self.assertEqual(set(result.keys()), EXPECTED_QUICKSTART_KEYS)

    def test_quickstart_whole_module_provenance_fail_closed(self) -> None:
        pfrc_path = ROOT / "scripts" / "portable_figure_report_checks.py"
        if os.name != "nt":
            mode = stat.S_IMODE(pfrc_path.stat().st_mode)
            self.assertTrue(mode & 0o111, f"Expected executable bit on {pfrc_path}, got {oct(mode)}")

        qs_path = ROOT / "codes" / "chapters" / "ch00" / "quickstart_demo.py"
        self.assertTrue(pfrc._quickstart_module_matches_pinned_ast(qs_path))
        ok_live, _ = pfrc._generator_input_matches(
            pfrc._QUICKSTART_DEMO_REL,
            pfrc._PRE_CLI_QUICKSTART_FILE_SHA256,
            qs_path,
            None,
        )
        self.assertTrue(ok_live)

        # Wrong embedded SHA or wrong rel_path must fail closed even on untouched quickstart_demo.py
        ok_bad_sha, _ = pfrc._generator_input_matches(
            pfrc._QUICKSTART_DEMO_REL,
            "0" * 64,
            qs_path,
            None,
        )
        self.assertFalse(ok_bad_sha)
        ok_bad_rel, _ = pfrc._generator_input_matches(
            "codes/chapters/ch00/other.py",
            pfrc._PRE_CLI_QUICKSTART_FILE_SHA256,
            qs_path,
            None,
        )
        self.assertFalse(ok_bad_rel)

        src = qs_path.read_text(encoding="utf-8")
        adversarial_mutations = {
            "kernel_constant": src.replace("fs = 16000", "fs = 16001", 1),
            "import_hijack": "import os\n" + src,
            "extra_function": src + "\ndef _backdoor_helper():\n    return 1\n",
            "decorated_function": src.replace(
                "def build_parser(",
                "@staticmethod\ndef build_parser(",
                1,
            ),
            "main_guard_payload": src.replace(
                "raise SystemExit(main())",
                "print('injected')\n    raise SystemExit(main())",
                1,
            ),
            "duplicate_function": src + "\ndef main(argv=None):\n    return 0\n",
        }
        with tempfile.TemporaryDirectory(prefix="omni-qs-ast-") as tmp:
            for label, mutated_src in adversarial_mutations.items():
                with self.subTest(mutation=label):
                    mutated = Path(tmp) / f"qs_{label}.py"
                    mutated.write_text(mutated_src, encoding="utf-8")
                    self.assertFalse(
                        pfrc._quickstart_module_matches_pinned_ast(mutated),
                        f"AST allowlist failed to reject {label}",
                    )
                    ok, _ = pfrc._generator_input_matches(
                        pfrc._QUICKSTART_DEMO_REL,
                        pfrc._PRE_CLI_QUICKSTART_FILE_SHA256,
                        mutated,
                        None,
                    )
                    self.assertFalse(ok, f"Dual-SHA provenance failed to reject {label}")

    def test_first_omni_lab_invalid_cli_and_api_bounds(self) -> None:
        bad_cli_cases = (
            ("--pool", "0"),
            ("--pool", "-1"),
            ("--pool", "999999"),
            ("--q-max", "0"),
            ("--q-max", "-1"),
            ("--bits", "0"),
            ("--bits", "-2"),
            ("--bits", "20"),
            ("--pool", "8", "--bits", "5"),
            ("--vad-eot", "-5"),
        )
        for args in bad_cli_cases:
            with self.subTest(cli_args=args):
                proc = self._run_py("codes/chapters/ch00/first_omni_lab.py", *args)
                self.assertEqual(
                    proc.returncode,
                    2,
                    f"first_omni_lab.py {args} returned {proc.returncode}, expected 2.\n"
                    f"STDERR:\n{proc.stderr}",
                )
                self.assertTrue(proc.stderr.strip(), f"Expected friendly stderr message for {args}")
                self.assertNotIn("Traceback", proc.stdout + proc.stderr)

        bad_api_kwargs = (
            {"hop": 0},
            {"hop": -10},
            {"fs": 0},
            {"fs": True},
            {"dur": 0.0},
            {"dur": -1.0},
            {"dur": math.inf},
            {"dur": math.nan},
            {"n_fft": 1},
            {"n_mels": 0},
        )
        for kw in bad_api_kwargs:
            with self.subTest(api_kwargs=kw):
                with self.assertRaises(ValueError):
                    first_omni_lab.run_first_omni_lab(quiet=True, **kw)

    def test_lab03_implnote_present_bilingual_and_theme_clean(self) -> None:
        html = _read_utf8("assets/readme/lab/lab03_flow_matching_ode.html")
        header_match = re.search(r"<header\b[^>]*>(.*?)</header>", html, re.DOTALL | re.IGNORECASE)
        self.assertIsNotNone(header_match, "Missing <header> in lab03_flow_matching_ode.html")
        header_html = header_match.group(1)
        self.assertIn('data-i18n="implnote"', header_html)
        self.assertNotIn("color:#475569", header_html)

        zh_block = re.search(r"\bzh\s*:\s*\{(.*?)\n\s*\}", html, re.DOTALL)
        en_block = re.search(r"\ben\s*:\s*\{(.*?)\n\s*\}", html, re.DOTALL)
        self.assertIsNotNone(zh_block, "Missing I18N.zh block in lab03_flow_matching_ode.html")
        self.assertIsNotNone(en_block, "Missing I18N.en block in lab03_flow_matching_ode.html")

        zh_note = re.search(r"""implnote\s*:\s*(['"])(.+?)\1""", zh_block.group(1), re.DOTALL)
        en_note = re.search(r"""implnote\s*:\s*(['"])(.+?)\1""", en_block.group(1), re.DOTALL)
        self.assertIsNotNone(zh_note, "Missing non-empty I18N.zh.implnote")
        self.assertIsNotNone(en_note, "Missing non-empty I18N.en.implnote")
        self.assertIsNone(
            CJK_FULLWIDTH_RE.search(en_note.group(2)),
            f"CJK/fullwidth found in I18N.en.implnote: {en_note.group(2)}",
        )


if __name__ == "__main__":
    unittest.main()
