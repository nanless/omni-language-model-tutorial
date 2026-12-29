"""Adversarial regression suite for Markdown/HTML helpers, static sites (ZH/EN), and PDF pure builders.

Locks in publication pipeline invariants from Rounds 1-5:
- Markdown/HTML boundaries (`scripts/build_markdown_helpers.py`), including R2-S07 blockquote lists.
- Site builders, responsive CSS, MathJax overflow/assistive containment, and `scripts/inline_layout.js`.
- Built `site/` and `site_en/` HTML structural, accessibility, audio, offline, anchor, and permission checks.
- PDF builder pure functions (`scripts/build_pdf.py`, `scripts/build_pdf_en.py`, `scripts/pdf_math.js`).
"""
from __future__ import annotations

from collections import Counter
from html.parser import HTMLParser
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import unittest

from scripts import build_markdown_helpers as md_helpers
from scripts import build_pdf, build_pdf_en, build_site, build_site_en, chapter_anchors, quality_check
from scripts.legacy_redirects import active_legacy_html_redirects
from scripts.manifest_utils import (
    STANDALONE_SITE_PAGES,
    active_architecture,
    active_volume_keys,
    authored_chapters,
    authored_exercise_docs,
    authored_research,
    chapter_by_code_pkg,
    chapter_by_id,
    chapter_section_prefix,
    exercise_doc_path,
    is_v3_active,
    load_manifest,
    manifest_figure_html_ids,
    quality_floors,
    v3_architecture,
    volume_pdf_gates,
)

ROOT = Path(__file__).resolve().parent.parent
SITE_ZH = ROOT / "site"
SITE_EN = ROOT / "site_en"
INLINE_LAYOUT_JS = ROOT / "scripts" / "inline_layout.js"
PDF_MATH_JS = ROOT / "scripts" / "pdf_math.js"


class _AudioAndDomInspector(HTMLParser):
    """Parse real HTML elements while ignoring text inside <script>/<style>/<pre>/<code>."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_stack: list[str] = []
        self._in_toc_sub_depth = 0
        self.toc_sub_texts: list[str] = []
        self.main_content_ids = 0
        self.skip_links: list[str] = []
        self.sidebar_drawers = 0
        self.audio_tags: list[dict[str, str | None]] = []
        self.autoplay_elements: list[str] = []
        self.external_asset_urls: list[tuple[str, str]] = []
        self.exercise_ids: set[str] = set()
        self.figure_ids: set[str] = set()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if self._skip_stack:
            if t in {"script", "style", "pre", "code"}:
                self._skip_stack.append(t)
            return
        if t in {"script", "style", "pre", "code"}:
            self._skip_stack.append(t)
            return

        attr_map = {k.lower(): v for k, v in attrs}
        cls_tokens = set((attr_map.get("class") or "").split())
        elem_id = attr_map.get("id") or ""

        if elem_id == "main-content":
            self.main_content_ids += 1
        if re.fullmatch(r"e\d{2}[a-z]?-\d{2}", elem_id):
            self.exercise_ids.add(elem_id)
        if t == "figure" and re.fullmatch(r"fig-\d+[a-z]?", elem_id):
            self.figure_ids.add(elem_id)

        if t == "a" and "skip-link" in cls_tokens:
            self.skip_links.append(attr_map.get("href") or "")
        if t == "details" and "sidebar-drawer" in cls_tokens:
            self.sidebar_drawers += 1
        if t == "ul" and "toc-sub" in cls_tokens:
            self._in_toc_sub_depth += 1

        if t == "audio":
            self.audio_tags.append(attr_map)
        if t in {"audio", "video"} and "autoplay" in attr_map:
            self.autoplay_elements.append(t)

        if t in {"script", "img", "audio", "video", "source", "iframe"}:
            src = (attr_map.get("src") or "").strip()
            if src.startswith(("http://", "https://", "//")):
                self.external_asset_urls.append((t, src))
        if t == "link":
            href = (attr_map.get("href") or "").strip()
            if href.startswith(("http://", "https://", "//")):
                self.external_asset_urls.append((t, href))

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if self._skip_stack:
            if self._skip_stack[-1] == t:
                self._skip_stack.pop()
            return
        if t == "ul" and self._in_toc_sub_depth > 0:
            self._in_toc_sub_depth -= 1

    def handle_data(self, data: str) -> None:
        if self._skip_stack:
            return
        if self._in_toc_sub_depth > 0 and data.strip():
            self.toc_sub_texts.append(data)


class TestMarkdownAndBlockquoteHelpers(unittest.TestCase):
    """Tests for `scripts/build_markdown_helpers.py`."""

    def test_normalize_blockquote_lists_inserts_blank_separator_and_renders_real_lists(self) -> None:
        # R2-S07: header line immediately followed by `> - ` bullet list
        md_bullets = (
            "> **最小操作要点**\n"
            "> - 第一条：保留因果卷积状态\n"
            "> - 第二条：互补窗重叠相加\n"
        )
        normalized = md_helpers.normalize_blockquote_lists(md_bullets)
        self.assertEqual(
            normalized,
            "> **最小操作要点**\n"
            ">\n"
            "> - 第一条：保留因果卷积状态\n"
            "> - 第二条：互补窗重叠相加\n",
        )
        html = md_helpers.render_markdown(md_bullets)
        self.assertIn("<blockquote>", html)
        self.assertIn("<ul>", html)
        self.assertIn("<li>第一条：保留因果卷积状态</li>", html)
        self.assertIn("<li>第二条：互补窗重叠相加</li>", html)

        # Ordered list inside blockquote
        md_ordered = (
            "> **步骤**\n"
            "> 1. 采样与量化\n"
            "> 2. 残差编码\n"
        )
        html_ord = md_helpers.render_markdown(md_ordered)
        self.assertIn("<blockquote>", html_ord)
        self.assertIn("<ol>", html_ord)
        self.assertIn("<li>采样与量化</li>", html_ord)
        self.assertIn("<li>残差编码</li>", html_ord)

        # Nested blockquote preserves exact prefix depth and CRLF endings
        nested_crlf = "> > **Nested**\r\n> > - alpha\r\n> > - beta\r\n"
        self.assertEqual(
            md_helpers.normalize_blockquote_lists(nested_crlf),
            "> > **Nested**\r\n> >\r\n> > - alpha\r\n> > - beta\r\n",
        )

    def test_normalize_blockquote_lists_preserves_fenced_code_and_raw_pre(self) -> None:
        samples = [
            "```markdown\n> **Header inside fence**\n> - must stay untouched\n```\n",
            "~~~text\n> Title\n> 1. literal line\n~~~\n",
            "> ```text\n> Header inside quoted fence\n> - not a bullet list\n> ```\n",
            "<pre><code>> Header inside raw pre\n> - must stay untouched</code></pre>\n",
        ]
        for sample in samples:
            with self.subTest(sample=sample[:32]):
                self.assertEqual(md_helpers.normalize_blockquote_lists(sample), sample)

    def test_normalize_blockquote_lists_preserves_tight_multiline_continuations_and_hr(self) -> None:
        tight_list = (
            "> **清单**\n"
            ">\n"
            "> - 第一项\n"
            ">   延续说明行\n"
            "> - 第二项\n"
            ">   另一段延续行\n"
        )
        # Already separated: must remain byte-for-byte identical (no extra blank `>` lines)
        self.assertEqual(md_helpers.normalize_blockquote_lists(tight_list), tight_list)

        # Horizontal rule `> ---` must NOT be mistaken for a list item
        hr_sample = "> 段落一\n> ---\n> 段落二\n"
        self.assertEqual(md_helpers.normalize_blockquote_lists(hr_sample), hr_sample)

    def test_shield_math_protects_table_pipes_and_code_blocks(self) -> None:
        source = (
            "```python\n"
            'expr = "$x < y$"\n'
            "```\n\n"
            "Inline `$a < b$` and math $x < y$.\n\n"
            "| Formula | Meaning |\n"
            "|---|---|\n"
            "| $p(y \\mid x)$ | posterior |\n"
            "| $|X|^2$ | power |\n"
        )
        html = md_helpers.render_markdown(source)
        self.assertIn("expr = &quot;$x &lt; y$&quot;", html)
        self.assertNotIn("expr = &quot;$x \\lt", html)
        self.assertIn("<code>$a &lt; b$</code>", html)
        self.assertIn(r"$x \lt  y$", html)
        self.assertIn("<td>$|X|^2$</td>", html)
        self.assertEqual(html.count("<td>"), 4)

    def test_validate_url_schemes_allows_safe_and_rejects_unsafe(self) -> None:
        md_helpers.validate_url_schemes(
            '<a href="01.html#sec-1">ok</a>'
            '<a href="https://example.org/doc">ext</a>'
            '<a href="mailto:test@example.org">mail</a>'
            '<img src="../figures/fig00.png">'
        )
        for bad_html in (
            '<a href="javascript:alert(1)">xss</a>',
            '<script src="//cdn.example.com/mathjax.js"></script>',
            '<img src="data:image/svg+xml,<svg/>">',
            '<a href="file:///etc/passwd">local</a>',
        ):
            with self.subTest(bad_html=bad_html):
                with self.assertRaises(ValueError):
                    md_helpers.validate_url_schemes(bad_html)


class TestSiteBuildersAndCssInvariants(unittest.TestCase):
    """Tests for `scripts/build_site.py`, `scripts/build_site_en.py`, and `scripts/inline_layout.js`."""

    def test_strip_tags_unescapes_html_entities_preventing_toc_double_escape(self) -> None:
        # R3-Audit-1 P1-03: strip_tags must unescape entities before sidebar calls html.escape()
        self.assertEqual(
            build_site.strip_tags("0.1 Sampling &amp; <code>Quantization</code> &lt;16-bit&gt;"),
            "0.1 Sampling & Quantization <16-bit>",
        )
        raw_html = "<h2>0.1 Sampling &amp; Quantization &lt;PCM&gt;</h2><p>Body</p>"
        _, toc = build_site.assign_heading_ids(raw_html)
        self.assertEqual(toc, [(2, "sec-0-1", "0.1 Sampling & Quantization <PCM>")])

        manifest = load_manifest()
        sample_ch = next(
            (ch for ch in authored_chapters(manifest) if ch["id"] != "overview"),
            authored_chapters(manifest)[0],
        )
        sample_html = build_site.chapter_site_html(sample_ch)
        zh_sidebar = build_site.render_sidebar(manifest, sample_html, toc)
        en_sidebar = build_site_en.render_sidebar_en(manifest, sample_html, toc)
        for sidebar in (zh_sidebar, en_sidebar):
            self.assertIn("0.1 Sampling &amp; Quantization &lt;PCM&gt;", sidebar)
            self.assertNotIn("&amp;amp;", sidebar)
            self.assertNotIn("&amp;lt;", sidebar)
            self.assertNotIn("&amp;gt;", sidebar)

    def test_site_css_contains_mobile_grid_mathjax_overflow_and_assistive_containment(self) -> None:
        css = build_site.SITE_CSS
        # R2-S01: mobile grid track uses minmax(0, 1fr) so wide code/math never stretches viewport
        media_m = re.search(r"@media\s*\(max-width:\s*920px\)\s*\{(.*)\}", css, re.S)
        self.assertIsNotNone(media_m, "Missing @media (max-width: 920px) block in SITE_CSS")
        self.assertRegex(
            media_m.group(1),
            r"\.layout\s*\{[^}]*grid-template-columns:\s*minmax\(0,\s*1fr\)",
        )
        # R2-S02: display MathJax container allows shrinking (min-width: 0 !important) + horizontal scroll
        mjx_m = re.search(r'mjx-container\[display="true"\]\s*\{([^}]*)\}', css, re.S)
        self.assertIsNotNone(mjx_m, 'Missing mjx-container[display="true"] block in SITE_CSS')
        self.assertIn("min-width: 0 !important", mjx_m.group(1))
        self.assertIn("overflow-x: auto", mjx_m.group(1))
        # R3-Audit-1 P1-01: assistive MathML contained to 1px x 1px so it never widens mobile scrollWidth
        assist_m = re.search(r"mjx-assistive-mml\s*\{([^}]*)\}", css, re.S)
        self.assertIsNotNone(assist_m, "Missing mjx-assistive-mml containment rule in SITE_CSS")
        self.assertIn("width: 1px !important", assist_m.group(1))
        self.assertIn("height: 1px !important", assist_m.group(1))
        self.assertIn("overflow: hidden !important", assist_m.group(1))

    def test_inline_layout_js_namespace_audio_mutex_and_lang_pill_hash(self) -> None:
        js = INLINE_LAYOUT_JS.read_text(encoding="utf-8")
        self.assertIn("window.OmniTutorialLayout", js)
        self.assertNotIn("ArrayTutorialLayout", js)
        # Global <audio> play-mutex
        self.assertIn('document.addEventListener("play"', js)
        self.assertIn('target.tagName !== "AUDIO"', js)
        self.assertIn("audio.pause()", js)
        # .lang-pill hash preservation across language toggles
        self.assertIn(".lang-pill a[hreflang]", js)
        self.assertIn("location.hash", js)
        self.assertIn("hashchange", js)
        # Sidebar drawer stays expanded so mobile slide-over rail never opens empty
        self.assertIn(".sidebar-drawer", js)
        self.assertIn('drawer.setAttribute("open", "")', js)
        self.assertNotIn('drawer.removeAttribute("open")', js)
        # P2-1: Backticked inline exercise IDs (E10-02, E21-12, etc.) stay unbroken
        self.assertIn("tutorial-ex-id", js)
        self.assertIn('codeEl.style.whiteSpace = "nowrap"', js)
        self.assertIn('codeEl.style.wordBreak = "keep-all"', js)

    def test_web_math_fit_js_and_manifest_title_delimiters(self) -> None:
        # P0-1/P1-1: Web display math fitter checks mlabeledtr / data-table vs data-labels tag clearance
        fit_js = build_site.WEB_MATH_FIT_JS
        self.assertIn("measureLabeledEquation", fit_js)
        self.assertIn('svg[data-labels="true"]', fit_js)
        self.assertIn('svg[data-table="true"]', fit_js)
        self.assertIn('g[data-mml-node="mlabeledtr"]', fit_js)
        self.assertIn("TARGET_TAG_GAP_PX", fit_js)
        # P2-1/P2-2: SITE_CSS protects inline exercise IDs and equation links from mid-token splits
        self.assertIn('a[href*="-eq-"]', build_site.SITE_CSS)
        self.assertIn('a[href^="#eq-"]', build_site.SITE_CSS)
        self.assertIn("code.tutorial-ex-id", build_site.SITE_CSS)
        # P2-3: English chapter manifest titles use a consistent chapter delimiter across the book
        manifest = load_manifest()
        ch_by_id = {ch["id"]: ch for ch in manifest["chapters"]}
        if is_v3_active(manifest):
            for n in range(1, 38):
                cid = f"ch{n:02d}"
                self.assertIn(cid, ch_by_id)
                self.assertTrue(
                    ch_by_id[cid]["title_en"].startswith(f"Chapter {n} · "),
                    f"Unexpected v3 EN chapter delimiter for {cid}: {ch_by_id[cid]['title_en']!r}",
                )
            for ch in manifest["chapters"]:
                title_en = ch.get("title_en", "")
                self.assertNotRegex(
                    title_en,
                    r"^Chapter \d+[a-z]?\s*:",
                    f"Inconsistent v3 EN chapter delimiter: {title_en!r}",
                )
        else:
            for cid, expected_prefix in (
                ("ch09", "Chapter 9: "),
                ("ch10", "Chapter 10: "),
                ("ch11", "Chapter 11: "),
            ):
                if cid in ch_by_id:
                    self.assertTrue(ch_by_id[cid]["title_en"].startswith(expected_prefix))
            for ch in manifest["chapters"]:
                title_en = ch.get("title_en", "")
                self.assertNotRegex(title_en, r"^Chapter \d+[a-z]?\s+·", f"Inconsistent EN chapter delimiter: {title_en!r}")

    def test_enhance_body_html_audio_equations_figures_and_tables(self) -> None:
        md = (
            "## 1.1 Demo &amp; Test\n\n"
            "See Eq. `(1-1)` and Fig. 1. Listen to [Sample WAV](../codes/demo.wav) "
            "or [Remote](https://example.org/remote.wav).\n\n"
            "$$y = x + 1 \\tag{1-1}$$\n\n"
            "![Fig. 1-1 Demo plot](../figures_en/fig01_demo.png)\n\n"
            "| Metric | Value |\n|---|---|\n| SNR | 15 dB |\n\n"
            "```html\n<a href=\"../codes/in_code.wav\">code</a>\n```\n"
        )
        rendered = md_helpers.render_markdown(md)
        enhanced, toc = build_site.enhance_body_html(rendered, english=True)
        # Only local non-code .wav link gets an inline <audio class="audio-sample"> player
        self.assertEqual(enhanced.count('class="audio-sample"'), 1)
        self.assertIn('controls preload="none"', enhanced)
        self.assertNotIn("autoplay", enhanced.lower())
        self.assertNotIn("remote.wav\">Use", enhanced)
        # Equation anchor + prose auto-link
        self.assertIn('id="eq-1-1"', enhanced)
        self.assertIn('<a class="eq-ref" href="#eq-1-1">Eq. (1-1)</a>', enhanced)
        # Figure wrapper + prose auto-link
        self.assertIn('<figure id="fig-1" class="book-figure">', enhanced)
        self.assertIn('<a class="fig-ref" href="#fig-1">Fig. 1</a>', enhanced)
        # Accessible table wrapper + col scope
        self.assertIn('<th scope="col">Metric</th>', enhanced)
        self.assertIn('class="table-wrap" tabindex="0" role="region"', enhanced)
        # TOC entry cleanly unescaped
        self.assertEqual(toc[0][1], "sec-1-1")

    def test_chapter_09_anchors_equations_navigation_and_legacy_redirects(self) -> None:
        # 1. chapter_anchors.py synchronizes Chapter 9 headings while ignoring fenced code blocks
        sample_md = (
            "# Chapter 9 · Audio Data Engineering\n\n"
            "## 9.1 Scaling Laws\n\n"
            "### 9.3.2 MinHash Deduplication\n\n"
            "```markdown\n## 9.9 Inside Code Fence\n```\n"
        )
        anchored = chapter_anchors.synchronized(sample_md)
        self.assertIn('<a name="sec-9-1"></a>\n\n## 9.1 Scaling Laws', anchored)
        self.assertIn('<a name="sec-9-3-2"></a>\n\n### 9.3.2 MinHash Deduplication', anchored)
        self.assertNotIn("sec-9-9", anchored)
        self.assertEqual(chapter_anchors.synchronized(anchored), anchored)

        # 2. build_site.py anchors \tag{9-1} and auto-links ZH & EN prose refs + heading IDs + legacy redirect
        zh_html = build_site.render_markdown(
            "## 9.1 缩放律与清洗漏斗\n\n"
            "### 9.3.2 MinHash 去重\n\n"
            "参见式 (9-1)、式（9-2）以及公式 (9-1) 至 (9-2)。\n\n"
            "$$L(N, D) = A N^{-\\alpha} + B D^{-\\beta} \\tag{9-1}$$\n\n"
            "$$P_{\\text{hit}} = 1 - (1 - s^r)^b \\tag{9-2}$$\n"
        )
        zh_enhanced, zh_toc = build_site.enhance_body_html(zh_html, english=False)
        self.assertEqual([(lvl, hid) for lvl, hid, _ in zh_toc], [(2, "sec-9-1"), (3, "sec-9-3-2")])
        self.assertIn('id="eq-9-1"', zh_enhanced)
        self.assertIn('id="eq-9-2"', zh_enhanced)
        self.assertIn('<a class="eq-ref" href="#eq-9-1">式 (9-1)</a>', zh_enhanced)
        self.assertIn('<a class="eq-ref" href="#eq-9-2">式（9-2）</a>', zh_enhanced)

        en_html = build_site_en.render_markdown(
            "## 9.1 Scaling Laws\n\n"
            "### 9.3.2 MinHash Deduplication\n\n"
            "See Eq. (9-1), Eq. `(9-2)`, and Eqs. (9-1)–(9-2).\n\n"
            "$$L(N, D) = A N^{-\\alpha} + B D^{-\\beta} \\tag{9-1}$$\n\n"
            "$$P_{\\text{hit}} = 1 - (1 - s^r)^b \\tag{9-2}$$\n"
        )
        en_enhanced, en_toc = build_site.enhance_body_html(en_html, english=True)
        self.assertEqual([(lvl, hid) for lvl, hid, _ in en_toc], [(2, "sec-9-1"), (3, "sec-9-3-2")])
        self.assertIn('id="eq-9-1"', en_enhanced)
        self.assertIn('id="eq-9-2"', en_enhanced)

        # 3. Legacy HTML redirect stubs point historical slugs to their current canonical pages
        manifest = load_manifest()
        redirects = active_legacy_html_redirects(manifest=manifest)
        data_ch = chapter_by_code_pkg("ch09", manifest)
        if "10a_data-engineering-and-multimodal-pretraining.html" in redirects:
            self.assertEqual(
                redirects["10a_data-engineering-and-multimodal-pretraining.html"],
                data_ch["html"],
            )
        if "18_multilingual-clinical-bioacoustics.html" in redirects:
            if is_v3_active(manifest):
                self.assertEqual(
                    redirects["18_multilingual-clinical-bioacoustics.html"],
                    chapter_by_id("ch37", manifest)["html"],
                )
                self.assertEqual(
                    redirects["09_full-duplex-dialogue.html"],
                    chapter_by_id("ch18", manifest)["html"],
                )
                self.assertEqual(
                    redirects["14_streaming-serving-edge.html"],
                    chapter_by_id("ch22", manifest)["html"],
                )
                self.assertEqual(
                    redirects["19_embodied-av-avatars-gui-agents.html"],
                    chapter_by_id("ch37", manifest)["html"],
                )
            else:
                try:
                    clin_ch = chapter_by_code_pkg("ch19", manifest)
                except KeyError:
                    clin_ch = None
                if clin_ch is not None:
                    self.assertEqual(
                        redirects["18_multilingual-clinical-bioacoustics.html"],
                        clin_ch["html"],
                    )
                else:
                    self.assertTrue(
                        redirects["18_multilingual-clinical-bioacoustics.html"].endswith(".html")
                    )

        # 4. ZH & EN sidebars include data-engineering chapter & hub shortcuts without duplicating nav groups
        ex_docs = authored_exercise_docs(manifest)
        first_ex_html = ex_docs[0]["html"] if ex_docs else None
        zh_sidebar = build_site.render_sidebar(manifest, data_ch["html"], zh_toc)
        en_sidebar = build_site_en.render_sidebar_en(manifest, data_ch["html"], en_toc)
        for sidebar in (zh_sidebar, en_sidebar):
            self.assertIn(data_ch["html"], sidebar)
            self.assertIn("research/index.html", sidebar)
            self.assertIn("labs.html", sidebar)
            if first_ex_html:
                self.assertIn(first_ex_html, sidebar)
            group_ids = re.findall(r'data-group="([^"]+)"', sidebar)
            self.assertGreater(len(group_ids), 0)
            self.assertEqual(len(group_ids), len(set(group_ids)), f"Duplicate sidebar groups: {group_ids}")
            if not is_v3_active(manifest):
                self.assertEqual(sidebar.count('data-group="g5"'), 1)
    def test_gfm_details_renders_markdown_math_tables_lists_and_code_in_site_and_pdf(self) -> None:
        sample = (
            "#### E01-01：采样与量化边界\n\n"
            "**题目**：分析采样率 $f_s = 24\\text{ kHz}$。\n\n"
            "<details>\n"
            "<summary>💡 思路提示与常见误区（$f_s < 48\\text{ kHz}$）</summary>\n\n"
            "先检查 **奈奎斯特频率** 与 *混叠边界*，比较 $x^2$ 与 $a < b$：\n\n"
            "> **常见误区**\n"
            "> - 混淆帧率与采样率\n"
            "> - 漏算量化比特深度\n\n"
            "</details>\n\n"
            "<details><summary>✅ 参考答案（点击展开）</summary>\n\n"
            "**参考答案**：代入公式：\n\n"
            "$$y = x^2 + 1 \\tag{1-1}$$\n\n"
            "| Formula | Meaning |\n"
            "|---|---|\n"
            "| $p(y \\mid x)$ | posterior |\n"
            "| $|X|^2$ | power |\n\n"
            "```html\n"
            "<details><summary>Literal inside solution</summary></details>\n"
            "```\n\n"
            "<details>\n"
            "<summary>Nested note</summary>\n\n"
            "Nested **detail** with $z^2$.\n\n"
            "</details>\n\n"
            "</details>\n\n"
            "1. List question\n\n"
            "   <details>\n"
            "   <summary>💡 Intuition Hint</summary>\n\n"
            "   Check **bold** inside list.\n\n"
            "   </details>\n\n"
            "Inline `<details><summary>raw</summary></details>` stays code.\n\n"
            "```markdown\n"
            "<details>\n"
            "<summary>Literal fence</summary>\n\n"
            "**must not parse**\n"
            "</details>\n"
            "```\n"
        )
        for label, renderer in (
            ("build_site", build_site.render_markdown),
            ("build_site_en", build_site_en.render_markdown),
            ("build_pdf", build_pdf.render_markdown),
        ):
            with self.subTest(renderer=label):
                html = renderer(sample)
                # No invalid <p><details> wrapper
                self.assertNotIn("<p><details", html)
                # Summary math `<` escaped cleanly
                self.assertIn(r"<summary>💡 思路提示与常见误区（$f_s \lt  48\text{ kHz}$）</summary>", html)
                # Inner Markdown formatting, math, blockquote lists, display math, and tables parsed
                self.assertIn("<strong>奈奎斯特频率</strong>", html)
                self.assertIn("<em>混叠边界</em>", html)
                self.assertIn("$x^2$", html)
                self.assertIn(r"$a \lt  b$", html)
                self.assertIn("<blockquote>", html)
                self.assertIn("<li>混淆帧率与采样率</li>", html)
                self.assertIn(r"$$y = x^2 + 1 \tag{1-1}$$", html)
                self.assertIn("<table>", html)
                self.assertIn("<td>$p(y \\mid x)$</td>", html)
                self.assertIn("<td>$|X|^2$</td>", html)
                # Nested <details> and list-indented <details> rendered cleanly
                self.assertIn("Nested <strong>detail</strong> with $z^2$.", html)
                self.assertIn("Check <strong>bold</strong> inside list.", html)
                # Code fence containing </details> inside <details> did not break outer block
                self.assertIn("&lt;details&gt;&lt;summary&gt;Literal inside solution&lt;/summary&gt;&lt;/details&gt;", html)
                # Inline code and outer fenced <details> were NOT transformed
                self.assertIn("<code>&lt;details&gt;&lt;summary&gt;raw&lt;/summary&gt;&lt;/details&gt;</code>", html)
                self.assertIn("**must not parse**", html)

    def test_web_details_stay_collapsed_styled_accessible_and_protect_summary_links(self) -> None:
        zh_md = (
            "#### E01-01：演示题\n\n"
            "**题目**：参见式 (1-1)。\n\n"
            "<details>\n"
            "<summary>💡 思路提示与常见误区（式 (1-1)）</summary>\n\n"
            "提示正文参见式 (1-1)。\n\n"
            "</details>\n\n"
            "<details>\n"
            "<summary>✅ 参考答案（点击展开）</summary>\n\n"
            "$$y = x^2 \\tag{1-1}$$\n\n"
            "| 指标 | 数值 |\n|---|---|\n| SNR | 20 dB |\n\n"
            "</details>\n\n"
            "<details open>\n"
            "<summary>Explicitly open note</summary>\n\n"
            "Kept open when authored with `open`.\n\n"
            "</details>\n"
        )
        zh_html, _ = build_site.enhance_body_html(build_site.render_markdown(zh_md), english=False)
        # Hint and solution classified and collapsed by default on web (no forced open)
        self.assertIn('<details class="tutorial-disclosure tutorial-hint">', zh_html)
        self.assertIn('<details class="tutorial-disclosure tutorial-solution">', zh_html)
        self.assertNotIn('<details class="tutorial-disclosure tutorial-hint" open', zh_html)
        self.assertNotIn('<details class="tutorial-disclosure tutorial-solution" open', zh_html)
        # Explicit author open attribute preserved
        self.assertIn('<details class="tutorial-disclosure" open>', zh_html)
        # No nested <a> link injected inside <summary>, while body prose still auto-links
        self.assertIn("<summary>💡 思路提示与常见误区（式 (1-1)）</summary>", zh_html)
        self.assertIn('提示正文参见<a class="eq-ref" href="#eq-1-1">式 (1-1)</a>', zh_html)
        # Inner equation anchored & inner table wrapped with scope="col"
        self.assertIn('id="eq-1-1"', zh_html)
        self.assertIn('<th scope="col">指标</th>', zh_html)
        self.assertIn('class="table-wrap"', zh_html)

        # English summaries classify cleanly and stay collapsed by default
        en_md = (
            "<details>\n<summary>💡 Intuition Hint &amp; Common Pitfalls</summary>\n\nHint body.\n\n</details>\n\n"
            "<details>\n<summary>✅ Reference Answer (Click to Expand)</summary>\n\nAnswer body.\n\n</details>\n"
        )
        en_html, _ = build_site.enhance_body_html(build_site_en.render_markdown(en_md), english=True)
        self.assertIn('<details class="tutorial-disclosure tutorial-hint">', en_html)
        self.assertIn('<details class="tutorial-disclosure tutorial-solution">', en_html)
        self.assertNotIn(" open", en_html)

        # Sidebar drawer is untouched by enhance_details
        sidebar = '<details class="sidebar-drawer" open><summary class="sidebar-toggle">Nav</summary></details>'
        self.assertEqual(build_site.enhance_details(sidebar, force_open=True, pdf_box_classes=True), sidebar)

        # SITE_CSS, WEB_MATH_FIT_JS, and inline_layout.js support disclosures cleanly
        css = build_site.SITE_CSS
        self.assertIn("details.tutorial-disclosure", css)
        self.assertIn("details.tutorial-hint", css)
        self.assertIn("details.tutorial-solution", css)
        self.assertIn(":focus-visible", css)
        self.assertIn(".tutorial-disclosure-toolbar", css)
        self.assertIn('addEventListener("toggle"', build_site.WEB_MATH_FIT_JS)

        js = INLINE_LAYOUT_JS.read_text(encoding="utf-8")
        self.assertIn("classifyDisclosures", js)
        self.assertIn("initDisclosureToolbar", js)
        self.assertIn("firstDetailsIdx", js)
        self.assertIn("openDetailsForHash", js)
        self.assertIn("tutorialPrintOpened", js)


class TestBuiltSitesHtmlInvariants(unittest.TestCase):
    """Whole-site invariant checks across all dynamically authored ZH (`site/`) and EN (`site_en/`) HTML files."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.manifest = load_manifest()
        cls.active_redirects = active_legacy_html_redirects(manifest=cls.manifest)
        cls.expected_page_count = len(authored_chapters(cls.manifest)) + len(authored_research(cls.manifest))
        cls.site_data: dict[str, dict[str, tuple[str, _AudioAndDomInspector]]] = {}
        for label, site_dir in (("zh", SITE_ZH), ("en", SITE_EN)):
            pages: dict[str, tuple[str, _AudioAndDomInspector]] = {}
            for html_file in sorted(site_dir.rglob("*.html")):
                rel = html_file.relative_to(site_dir).as_posix()
                if rel in cls.active_redirects:
                    continue
                raw = html_file.read_text(encoding="utf-8")
                inspector = _AudioAndDomInspector()
                inspector.feed(raw)
                inspector.close()
                pages[rel] = (raw, inspector)
            cls.site_data[label] = pages

    def test_both_sites_have_expected_page_counts_and_permissions(self) -> None:
        chapters = authored_chapters(self.manifest)
        handbooks = authored_research(self.manifest)
        all_ex_docs = authored_exercise_docs(self.manifest)
        floors = quality_floors(self.manifest)
        v3_floors = v3_architecture(self.manifest).get("quality_floors_v3") if is_v3_active(self.manifest) else None
        min_chapters = int(v3_floors["min_chapters"]) if isinstance(v3_floors, dict) and "min_chapters" in v3_floors else floors["min_chapters"]
        min_handbooks = int(v3_floors["min_research_handbooks"]) if isinstance(v3_floors, dict) and "min_research_handbooks" in v3_floors else floors["min_research_handbooks"]

        self.assertGreaterEqual(len(chapters), min_chapters)
        self.assertGreaterEqual(len(handbooks), min_handbooks)

        active_arch = active_architecture(self.manifest)
        interactive_pages = (
            set(STANDALONE_SITE_PAGES)
            if active_arch
            else {"glossary.html", "ecosystem.html"}
        )
        for label, site_dir in (("zh", SITE_ZH), ("en", SITE_EN)):
            english = label == "en"
            lang_ex_docs = [
                ex for ex in all_ex_docs if exercise_doc_path(ex, english=english, root=ROOT).is_file()
            ]
            extra_pages = (
                build_site._collect_v3_extra_pages(self.manifest, english=english, root=ROOT)
                if is_v3_active(self.manifest)
                else []
            )
            expected_pages: set[str] = set(interactive_pages)
            expected_pages.update(build_site.chapter_site_html(ch) for ch in chapters)
            expected_pages.update(f"research/{hb['html']}" for hb in handbooks)
            expected_pages.update(str(ex["html"]) for ex in lang_ex_docs)
            expected_pages.update(str(ep["out_rel_html"]) for ep in extra_pages)
            # Dynamic total = chapters + handbooks + workbooks + standalone hubs + v3 extension/ecosystem pages
            expected_total = (
                len(chapters)
                + len(handbooks)
                + len(lang_ex_docs)
                + len(interactive_pages)
                + len(extra_pages)
            )
            with self.subTest(site=label):
                actual_pages = set(self.site_data[label])
                self.assertTrue(interactive_pages.issubset(actual_pages))
                self.assertEqual(len(expected_pages), expected_total)
                self.assertEqual(len(actual_pages), expected_total)
                self.assertEqual(actual_pages, expected_pages)
                if os.name == "posix":
                    for path in (site_dir, site_dir / "research"):
                        mode = stat.S_IMODE(path.stat().st_mode)
                        self.assertEqual(mode & 0o755, 0o755)
                        self.assertEqual(mode & 0o002, 0)

    def test_accessibility_skip_link_unique_main_content_and_mobile_drawer(self) -> None:
        for label, pages in self.site_data.items():
            for rel, (_raw, ins) in pages.items():
                with self.subTest(site=label, page=rel):
                    self.assertIn("#main-content", ins.skip_links)
                    self.assertEqual(ins.main_content_ids, 1, f"{label}/{rel} must have unique #main-content")
                    self.assertEqual(ins.sidebar_drawers, 1, f"{label}/{rel} must have <details class='sidebar-drawer'>")

    def test_zero_stale_bilingual_complete_tokens_and_zero_toc_double_escaping(self) -> None:
        for label, pages in self.site_data.items():
            for rel, (raw, ins) in pages.items():
                with self.subTest(site=label, page=rel):
                    self.assertNotIn("bilingual_complete", raw)
                    # Parsed text inside .toc-sub must NEVER contain literal HTML entities like &amp; or &lt;
                    for text in ins.toc_sub_texts:
                        self.assertNotIn("&amp;", text, f"Double-escaped &amp; in {label}/{rel} .toc-sub: {text!r}")
                        self.assertNotIn("&lt;", text, f"Double-escaped &lt; in {label}/{rel} .toc-sub: {text!r}")
                        self.assertNotIn("&gt;", text, f"Double-escaped &gt; in {label}/{rel} .toc-sub: {text!r}")
                    # Raw HTML inside .toc-sub must never contain &amp;amp;
                    for m in re.finditer(r'<ul class="toc-sub">.*?</ul>', raw, re.S):
                        self.assertNotIn("&amp;amp;", m.group(0))

    def test_audio_players_exact_counts_zero_autoplay_and_zero_external_cdns(self) -> None:
        for label, pages in self.site_data.items():
            total_audio = 0
            chapter_audio_sample = 0
            for rel, (raw, ins) in pages.items():
                self.assertEqual(ins.autoplay_elements, [], f"Autoplay found in {label}/{rel}")
                self.assertEqual(ins.external_asset_urls, [], f"External CDN/asset URL in {label}/{rel}: {ins.external_asset_urls}")
                for cdn in ("cdn.jsdelivr.net", "unpkg.com", "cdnjs.cloudflare.com", "fonts.googleapis.com"):
                    self.assertNotIn(cdn, raw, f"CDN reference {cdn} found in {label}/{rel}")
                for attrs in ins.audio_tags:
                    self.assertIn("controls", attrs, f"<audio> missing controls in {label}/{rel}")
                    self.assertEqual(attrs.get("preload"), "none", f"<audio> must set preload='none' in {label}/{rel}")
                    self.assertNotIn("autoplay", attrs, f"<audio> must not set autoplay in {label}/{rel}")
                    total_audio += 1
                    if "audio-sample" in (attrs.get("class") or "").split():
                        chapter_audio_sample += 1
            if not hasattr(self, "_site_audio_totals"):
                self._site_audio_totals = {}
            self._site_audio_totals[label] = (total_audio, chapter_audio_sample)
            from scripts.manifest_utils import load_manifest, quality_floors

            floors = quality_floors(load_manifest())
            with self.subTest(site=label):
                self.assertGreaterEqual(chapter_audio_sample, floors["min_site_audio_players"])
                self.assertGreater(total_audio, chapter_audio_sample)
        self.assertEqual(
            self._site_audio_totals["zh"],
            self._site_audio_totals["en"],
            "ZH and EN built sites must have 1:1 identical total and inline .audio-sample <audio> player counts",
        )

    def test_exercise_and_figure_anchors_exact_parity(self) -> None:
        manifest = self.manifest
        floors = quality_floors(manifest)
        zh_ex: set[str] = set()
        en_ex: set[str] = set()
        zh_figs: set[str] = set()
        en_figs: set[str] = set()
        for _rel, (_raw, ins) in self.site_data["zh"].items():
            zh_ex.update(ins.exercise_ids)
            zh_figs.update(ins.figure_ids)
        for _rel, (_raw, ins) in self.site_data["en"].items():
            en_ex.update(ins.exercise_ids)
            en_figs.update(ins.figure_ids)

        md_ex: set[str] = set()
        ex_re = re.compile(r'<a\s+(?:id|name)="(e\d{2}[a-z]?-\d{2})"\s*>\s*</a>')
        for ch in authored_chapters(manifest):
            md_ex.update(ex_re.findall((ROOT / "chapters" / ch["file"]).read_text(encoding="utf-8")))
        for ex_doc in authored_exercise_docs(manifest):
            ex_md = exercise_doc_path(ex_doc, english=False, root=ROOT)
            if ex_md.is_file():
                md_ex.update(ex_re.findall(ex_md.read_text(encoding="utf-8")))

        self.assertGreaterEqual(len(zh_ex), floors["min_exercises"])
        self.assertEqual(zh_ex, md_ex)
        self.assertEqual(zh_ex, en_ex)

        expected_figs = set(manifest_figure_html_ids(manifest))
        self.assertGreaterEqual(len(expected_figs), floors["min_figures"])
        self.assertEqual(zh_figs, expected_figs)
        self.assertEqual(en_figs, expected_figs)


class TestPdfBuilderPureFunctions(unittest.TestCase):
    """Pure-function and static-asset tests for `scripts/build_pdf.py`, `build_pdf_en.py`, and `pdf_math.js`."""

    def test_pdf_math_js_namespace_and_offline_mathjax(self) -> None:
        js = PDF_MATH_JS.read_text(encoding="utf-8")
        self.assertIn("window.OmniTutorialLayout", js)
        self.assertIn("window.OmniPdfMath", js)
        self.assertNotIn("ArrayTutorialLayout", js)
        self.assertNotIn("ArrayPdfMath", js)
        self.assertIn("../scripts/vendor/mathjax-3.2.2/", js)
        self.assertNotIn("cdn.jsdelivr.net", js)
        self.assertNotIn("unpkg.com", js)
        # P0-1/P1-1/P3-2: mlabeledtr / data-table vs data-labels tag-clearance scaling with >= 75% safe floor
        self.assertIn("measureLabeledEquation", js)
        self.assertIn('svg[data-labels="true"]', js)
        self.assertIn('svg[data-table="true"]', js)
        self.assertIn('g[data-mml-node="mlabeledtr"]', js)
        self.assertIn("SAFE_TAG_FLOOR_PCT = 75", js)
        self.assertIn("window.__pdfMathReady", js)
        # P2-5: Clean underscore/slash/dotted-API <wbr> wrapping for long table identifiers
        self.assertIn("insertIdentifierBreakHints", js)
        self.assertIn('document.createElement("wbr")', js)
        self.assertIn(r"/[_/]|\.(?=[A-Za-z]{4,})/.test(txt)", js)

    def test_pdf_css_box_lead_pagination_bib_tightening_and_eq_link_nowrap(self) -> None:
        css = build_pdf.PDF_CSS
        # P1-2: Prevent stranded 1-2 line solution/problem box leads with empty colored box tails
        self.assertIn(".tutorial-problem-box > p:first-child:not(:last-child)", css)
        self.assertIn(".tutorial-solution-box > p:first-child:not(:last-child)", css)
        self.assertIn(".tutorial-solution-box > p:has(+ table)", css)
        self.assertIn("blockquote > p:has(+ ol)", css)
        self.assertIn("p.tutorial-short-lead", css)
        self.assertIn("break-inside: avoid; page-break-inside: avoid;", css)
        self.assertIn("orphans: 3; widows: 3;", css)
        # P1-3: Gently tighten bibliography list and pre/table vertical margins to avoid sparse tails
        self.assertRegex(
            css,
            r"ol\.tutorial-bib-list,\s*ul\.tutorial-bib-list\s*\{[^}]*font-size:\s*0\.8[79]em;[^}]*line-height:\s*1\.40;",
        )
        self.assertRegex(css, r"pre\s*\{[^}]*margin:\s*0\.65em 0;")
        self.assertRegex(css, r"table\s*\{[^}]*margin:\s*0\.65em 0;")
        # P2-1/P2-2: Keep linked equation refs (#ch-*-eq-*) and backticked exercise/handbook IDs unbroken
        # (v2.0 excludes #ex* exercise-book TOC anchors from nowrap so long workbook titles wrap cleanly).
        self.assertRegex(
            css,
            r'a\[href\^="#e"\](?::not\(\[href\^="#ex"\]\))?,\s*a\[href\*="-eq-"\],\s*a\[href\^="#eq-"\][^{]*\{[^}]*white-space:\s*nowrap;',
        )
        self.assertRegex(css, r"code\.tutorial-ex-id,\s*\.tutorial-nowrap-id\s*\{[^}]*white-space:\s*nowrap;")
        # P2-Batch3+4 Option C v2.5: stale pre-renumbering selectors (ZH ch16 Safety, EN ch10 Voice Agent)
        # must not shrink those chapters' bibliographies into >65% trailing whitespace pages.
        self.assertNotIn('html[lang="zh-CN"] section.chap[data-chapter-id="ch16"] .tutorial-bib-list', css)
        self.assertNotIn('html[lang="en"] section.chap[data-chapter-id="ch10"] .tutorial-bib-list', css)

    def test_contains_unrendered_math_flags_tex_and_allows_usd_currency(self) -> None:
        must_flag = [
            r"Broken fraction $\frac{1}{2}$ in text",
            r"Display leftover $$x + y$$ here",
            "Fallback MathJax error message",
            r"Raw Greek \alpha in prose",
            r"Unrendered subscript $x_1 + x_2$",
            r"Unrendered superscript $a^2 = b^2$",
            r"Raw environment \begin{aligned} a &= b \end{aligned}",
            r"Raw operator \mathbf{H} \leq \varepsilon",
        ]
        for sample in must_flag:
            with self.subTest(must_flag=sample):
                self.assertTrue(build_pdf.contains_unrendered_math(sample))

        must_allow = [
            "Realtime voice API pricing is $0.06/min in steady state.",
            "Audio token rates: $0.15/$0.075 per 1M cached vs fresh tokens.",
            "Compare $32/M fresh input, $0.40/M cached input, and $64/M output.",
            "Self-hosted breakeven at $18,000/mo fixed vs $0.045/min API.",
            "Clean Chinese & English prose: 全模态模型 24 kHz / 12.5 Hz (SNR = 15.19 dB).",
        ]
        for sample in must_allow:
            with self.subTest(must_allow=sample):
                self.assertFalse(build_pdf.contains_unrendered_math(sample))

    def test_bookmark_plain_text_strips_html_entities_and_inline_tex(self) -> None:
        raw = r"3.2 <code>RVQ</code> &amp; FSQ: $\frac{\alpha + \beta}{2} \le \Delta_0$ &lt; $x_1^2$"
        plain = build_pdf.bookmark_plain_text(raw)
        self.assertNotIn("<", plain.replace(" < ", ""))
        self.assertNotIn("<code>", plain)
        self.assertNotIn("&amp;", plain)
        self.assertNotIn("&lt;", plain)
        self.assertNotIn("$", plain)
        self.assertNotIn(r"\frac", plain)
        self.assertNotIn(r"\alpha", plain)
        self.assertIn("RVQ & FSQ", plain)
        self.assertIn("α", plain)
        self.assertIn("β", plain)
        self.assertIn("≤", plain)
        self.assertIn("Δ", plain)

        display_raw = r"Heading with $$E = mc^2$$ &quot;quote&quot;"
        display_plain = build_pdf.bookmark_plain_text(display_raw)
        self.assertNotIn("$", display_plain)
        self.assertIn('"', display_plain)
        self.assertIn("E = mc²", display_plain)

    def test_validate_pdf_text_codepoints_accepts_cjk_and_rejects_kangxi_radicals(self) -> None:
        # Valid CJK + ASCII + math symbols must pass cleanly
        build_pdf.validate_pdf_text_codepoints(
            "全模态与语音语言模型教程：因果声码器、流匹配与全双工对话 (α ≤ β, 24 kHz, 98.09 dB)"
        )
        # Kangxi radicals (\u2f2f ⼯, \u2f94 ⾔, \u2fb3 ⾳) & CJK Radicals Supplement (\u2e80) must be rejected
        for radical in ("\u2f2f", "\u2f94", "\u2fb3", "\u2e80"):
            with self.subTest(radical=f"U+{ord(radical):04X}"):
                with self.assertRaises(SystemExit) as ctx:
                    build_pdf.validate_pdf_text_codepoints(f"正常正文包含异常部首 {radical} 字符")
                self.assertIn(f"U+{ord(radical):04X}", str(ctx.exception))

    def test_pdf_page_is_empty_and_sparse(self) -> None:
        self.assertTrue(build_pdf.pdf_page_is_empty("", 0))
        self.assertTrue(build_pdf.pdf_page_is_empty("   \n\t  ", 0))
        self.assertFalse(build_pdf.pdf_page_is_empty("", 1))
        self.assertFalse(build_pdf.pdf_page_is_empty("Section 1", 0))

        self.assertTrue(build_pdf.pdf_page_is_sparse("orphan line", 0, page_no=10))
        self.assertFalse(build_pdf.pdf_page_is_sparse("cover title", 0, page_no=1))
        self.assertFalse(build_pdf.pdf_page_is_sparse("caption", 1, page_no=10))

    def test_label_pdf_math_sources_protects_code_and_verifies_ledger(self) -> None:
        html = (
            "<!doctype html><html><head><title>T</title></head><body>"
            '<pre><code>price = "$x_1$"; tick = "`"</code></pre>'
            "<p>Inline code <code>$a + b$</code> and attr "
            '<span title="$ignored$">text</span>.</p>'
            "<p>Real inline $x < y$ and display:</p>"
            "<p>$$\\alpha + \\beta = \\gamma$$</p>"
            "</body></html>"
        )
        labeled = build_pdf.label_pdf_math_sources(html)
        sources = build_pdf.pdf_math_sources(labeled)

        self.assertEqual([s["id"] for s in sources], ["000001", "000002"])
        self.assertEqual(sources[0]["tex"], "$x < y$")
        self.assertEqual(sources[1]["tex"], r"$$\alpha + \beta = \gamma$$")
        for item in sources:
            self.assertEqual(item["sha256"], hashlib.sha256(item["tex"].encode("utf-8")).hexdigest())

        # Rendered span escapes `<` to `\lt ` while code blocks remain completely untouched
        self.assertIn(r'<span data-pdf-math-id="000001"', labeled)
        self.assertIn(r"$x \lt  y$</span>", labeled)
        self.assertIn('price = "$x_1$"; tick = "`"', labeled)
        self.assertIn("<code>$a + b$</code>", labeled)
        self.assertIn('title="$ignored$"', labeled)

        # Negative mutation: corrupted SHA-256 in ledger must fail verification
        tampered_sha = labeled.replace(sources[0]["sha256"], "0" * 64, 1)
        with self.assertRaises(SystemExit):
            build_pdf.pdf_math_sources(tampered_sha)

        # Negative mutation: non-contiguous ID in ledger must fail verification
        tampered_id = labeled.replace('"id": "000002"', '"id": "000003"', 1)
        with self.assertRaises(SystemExit):
            build_pdf.pdf_math_sources(tampered_id)

    def test_pdf_en_css_and_distinct_source_digests(self) -> None:
        self.assertIn("15.5px", build_pdf_en.PDF_EN_EXTRA_CSS)
        manifest = load_manifest()
        zh_digest = build_pdf.pdf_source_digest(manifest)
        en_digest = build_pdf_en.pdf_en_source_digest(manifest)
        self.assertRegex(zh_digest, r"^[0-9a-f]{12}$")
        self.assertRegex(en_digest, r"^[0-9a-f]{12}$")
        self.assertNotEqual(zh_digest, en_digest)

    def test_pdf_details_forced_open_box_classes_math_ledger_and_print_css(self) -> None:
        md = (
            "#### E02-01: Disclosure PDF Test\n\n"
            "**Problem**: Compute $x^2$.\n\n"
            "<details data-note=\"click to open\">\n"
            "<summary>💡 Intuition Hint & Common Pitfalls ($a < b$)</summary>\n\n"
            "Remember **Nyquist** and $f_s / 2$.\n\n"
            "</details>\n\n"
            "<details>\n"
            "<summary>✅ Reference Answer (Click to Expand)</summary>\n\n"
            "**Reference Answer**:\n\n"
            "$$y = x^2 + 1 \\tag{2-1}$$\n\n"
            "| Metric | Formula |\n|---|---|\n| Energy | $|X|^2$ |\n\n"
            "</details>\n\n"
            "<details open>\n"
            "<summary>Extra Note</summary>\n\n"
            "Already open.\n\n"
            "</details>\n\n"
            "```html\n<details><summary>Code</summary></details>\n```\n"
        )
        rendered = build_pdf.render_markdown(md)
        pdf_body = build_pdf.force_open_pdf_details(rendered)

        # Every content <details> has open forced ON (including when attr value contains "open")
        self.assertIn(
            '<details class="tutorial-disclosure tutorial-hint tutorial-hint-box" data-note="click to open" open>',
            pdf_body,
        )
        self.assertIn(
            '<details class="tutorial-disclosure tutorial-solution tutorial-solution-box" open>',
            pdf_body,
        )
        # Already-open <details> does not get duplicate open attributes
        self.assertIn('<details class="tutorial-disclosure" open>', pdf_body)
        self.assertNotIn("open open", pdf_body)
        # Raw code <details> stays escaped & untouched
        self.assertIn("&lt;details&gt;&lt;summary&gt;Code&lt;/summary&gt;&lt;/details&gt;", pdf_body)

        # Math inside <summary> and <details open> is cleanly labeled in the PDF math source ledger
        doc = f"<!doctype html><html><head><title>T</title></head><body>{pdf_body}</body></html>"
        labeled = build_pdf.label_pdf_math_sources(doc)
        sources = build_pdf.pdf_math_sources(labeled)
        tex_list = [item["tex"] for item in sources]
        self.assertIn("$x^2$", tex_list)
        self.assertIn(r"$a \lt  b$", tex_list)
        self.assertIn("$f_s / 2$", tex_list)
        self.assertIn(r"$$y = x^2 + 1 \tag{2-1}$$", tex_list)
        self.assertIn("$|X|^2$", tex_list)

        # PDF_CSS styles hint/solution disclosures with anti-stranding summary rules and hidden markers
        css = build_pdf.PDF_CSS
        self.assertIn(".tutorial-hint-box", css)
        self.assertIn("details.tutorial-solution", css)
        self.assertRegex(
            css,
            r"details\s*>\s*summary\s*\{[^}]*break-after:\s*avoid;\s*page-break-after:\s*avoid;",
        )
        self.assertIn("details > summary::-webkit-details-marker { display: none; }", css)
        self.assertIn(".tutorial-disclosure-toolbar { display: none !important; }", css)
        self.assertEqual(build_pdf._ROLE_FALLBACK_MAP.get("/Details"), "/Sect")
        self.assertEqual(build_pdf._ROLE_FALLBACK_MAP.get("/Summary"), "/P")

    def test_pdf_details_open_compact_mode_css_and_force_open(self) -> None:
        md = (
            '<details class="optional-deepdive" data-pdf-mode="open-compact">\n'
            "<summary>Optional Proof & Multi-Row Table</summary>\n\n"
            "Detailed derivation step.\n\n"
            "| Step | Expression |\n|---|---|\n| 1 | $x + y$ |\n\n"
            "</details>\n"
        )
        rendered = build_pdf.render_markdown(md)
        pdf_body = build_pdf.force_open_pdf_details(rendered)

        self.assertIn('data-pdf-mode="open-compact"', pdf_body)
        self.assertIn(
            '<details class="optional-deepdive tutorial-disclosure pdf-open-compact" data-pdf-mode="open-compact" open>',
            pdf_body,
        )
        self.assertNotIn("open open", pdf_body)

        css = build_pdf.PDF_CSS
        self.assertRegex(
            css,
            r'details\[data-pdf-mode="open-compact"\]\s*\{[^}]*font-size:\s*9pt;[^}]*line-height:\s*1\.42;[^}]*break-inside:\s*auto;\s*page-break-inside:\s*auto;',
        )
        self.assertRegex(
            css,
            r'details\[data-pdf-mode="open-compact"\]\s*>\s*summary\s*\{[^}]*break-after:\s*avoid;\s*page-break-after:\s*avoid;',
        )
        self.assertRegex(
            css,
            r'details\[data-pdf-mode="open-compact"\]\s+table\s*\{[^}]*font-size:\s*8\.5pt;',
        )
        self.assertRegex(
            css,
            r'details\.tutorial-disclosure,\s*\.tutorial-hint-box\s*\{[^}]*break-inside:\s*auto;\s*page-break-inside:\s*auto;',
        )
        self.assertRegex(
            css,
            r'\.tutorial-problem-box,\s*\.tutorial-solution-box,\s*\.tutorial-hint-box,\s*details\s*\{[^}]*break-inside:\s*auto;\s*page-break-inside:\s*auto;',
        )
        self.assertNotIn('.tutorial-hint-box:not([data-pdf-mode="open-compact"])', css)
        self.assertEqual(build_pdf._ROLE_FALLBACK_MAP.get("/Details"), "/Sect")
        self.assertEqual(build_pdf._ROLE_FALLBACK_MAP.get("/Summary"), "/P")

    def test_render_topbar_glossary_href_bilingual_and_stage_pages_rewrite(self) -> None:
        from scripts import stage_pages

        manifest = load_manifest()
        zh_root = build_site.render_topbar(manifest, "index.html", in_research=False, english=False)
        zh_res = build_site.render_topbar(manifest, "index.html", in_research=True, english=False)
        en_root = build_site.render_topbar(manifest, "index.html", in_research=False, english=True)
        en_res = build_site.render_topbar(manifest, "index.html", in_research=True, english=True)

        self.assertIn('href="glossary.html"', zh_root)
        self.assertIn('href="../glossary.html"', zh_res)
        self.assertNotIn('href="../docs/glossary.md"', zh_root)
        self.assertNotIn('href="../../docs/glossary.md"', zh_res)
        self.assertIn('href="../docs/glossary.md#english"', en_root)
        self.assertIn('href="../../docs/glossary.md#english"', en_res)
        app_a = chapter_by_id("appendix_a", manifest)
        app_a_sec = chapter_section_prefix(app_a)
        for html in (zh_root, zh_res, en_root, en_res):
            self.assertNotIn(f'{app_a["html"]}#sec-{app_a_sec}-3', html)

        self.assertIn('href="glossary.html"', stage_pages.guide_links(zh_root))
        self.assertIn('href="../glossary.html"', stage_pages.guide_links(zh_res))
        self.assertIn('href="../docs/glossary.html#english"', stage_pages.guide_links(en_root))
        self.assertIn('href="../../docs/glossary.html#english"', stage_pages.guide_links(en_res))

    def test_pdf_optimize_indexed_and_iccbased_lossless_recompression(self) -> None:
        import io
        import zlib
        import numpy as np
        from pypdf import PdfReader, PdfWriter
        from pypdf.generic import (
            ArrayObject,
            DictionaryObject,
            EncodedStreamObject,
            NameObject,
            NumberObject,
        )
        from scripts import pdf_optimize

        writer = PdfWriter()
        page = writer.add_blank_page(width=200, height=200)

        # Create a 3-channel /ICCBased profile stream (matching Chrome Headless output)
        icc_stream = EncodedStreamObject()
        icc_stream._data = zlib.compress(b"fake-srgb-icc-profile-payload" * 8, 6)
        icc_stream[NameObject("/N")] = NumberObject(3)
        icc_stream[NameObject("/Alternate")] = NameObject("/DeviceRGB")
        icc_stream[NameObject("/Filter")] = NameObject("/FlateDecode")
        icc_stream[NameObject("/Length")] = NumberObject(len(icc_stream._data))
        icc_ref = writer._add_object(icc_stream)

        # Image 1: 240x160 [/ICCBased ref] non-periodic chart with 32 unique RGB colors -> /Indexed 8-bit
        rng = np.random.default_rng(20261209)
        palette32 = rng.integers(0, 256, size=(32, 3), dtype=np.uint8)
        idx_grid = np.zeros((160, 240), dtype=np.uint8)
        idx_grid[0, :32] = np.arange(32, dtype=np.uint8)
        for _ in range(500):
            x0 = int(rng.integers(0, 232))
            y0 = int(rng.integers(1, 156))
            bw = int(rng.integers(2, 9))
            bh = int(rng.integers(1, 5))
            idx_grid[y0:y0 + bh, x0:x0 + bw] = np.uint8(rng.integers(1, 32))
        rgb_indexed_orig = palette32[idx_grid]
        raw_bytes_1 = rgb_indexed_orig.tobytes()
        comp_1 = zlib.compress(raw_bytes_1, 6)

        img1 = EncodedStreamObject()
        img1._data = comp_1
        img1.update({
            NameObject("/Type"): NameObject("/XObject"),
            NameObject("/Subtype"): NameObject("/Image"),
            NameObject("/Width"): NumberObject(240),
            NameObject("/Height"): NumberObject(160),
            NameObject("/BitsPerComponent"): NumberObject(8),
            NameObject("/ColorSpace"): ArrayObject([NameObject("/ICCBased"), icc_ref]),
            NameObject("/Filter"): NameObject("/FlateDecode"),
            NameObject("/Length"): NumberObject(len(comp_1)),
        })
        img1_ref = writer._add_object(img1)

        # Image 2: 96x64 [/ICCBased ref] continuous gradient (>256 unique colors) -> stays 24-bit [/ICCBased ref]
        yy = np.linspace(0, 255, 64, dtype=np.uint8)[:, None]
        xx = np.linspace(0, 255, 96, dtype=np.uint8)[None, :]
        rgb_cont_orig = np.stack(
            [
                np.broadcast_to(xx, (64, 96)),
                np.broadcast_to(yy, (64, 96)),
                ((xx.astype(int) + yy.astype(int)) // 2).astype(np.uint8),
            ],
            axis=-1,
        )
        raw_bytes_2 = rgb_cont_orig.tobytes()
        comp_2 = zlib.compress(raw_bytes_2, 1)

        img2 = EncodedStreamObject()
        img2._data = comp_2
        img2.update({
            NameObject("/Type"): NameObject("/XObject"),
            NameObject("/Subtype"): NameObject("/Image"),
            NameObject("/Width"): NumberObject(96),
            NameObject("/Height"): NumberObject(64),
            NameObject("/BitsPerComponent"): NumberObject(8),
            NameObject("/ColorSpace"): ArrayObject([NameObject("/ICCBased"), icc_ref]),
            NameObject("/Filter"): NameObject("/FlateDecode"),
            NameObject("/Length"): NumberObject(len(comp_2)),
        })
        img2_ref = writer._add_object(img2)

        page[NameObject("/Resources")] = DictionaryObject({
            NameObject("/XObject"): DictionaryObject({
                NameObject("/Im1"): img1_ref,
                NameObject("/Im2"): img2_ref,
            })
        })

        buf = io.BytesIO()
        stats = pdf_optimize.write_pdf_with_object_streams(writer, buf)
        self.assertEqual(stats["images_recompressed"], 2)
        self.assertGreater(stats["image_bytes_saved"], 0)

        buf.seek(0)
        reader = PdfReader(buf)
        xobjs = reader.pages[0]["/Resources"]["/XObject"]
        out_im1 = xobjs["/Im1"].get_object()
        out_im2 = xobjs["/Im2"].get_object()

        # Image 1 became [/Indexed [/ICCBased ref] 31 <palette>] with bit-identical pixels
        cs1 = out_im1["/ColorSpace"]
        self.assertIsInstance(cs1, ArrayObject)
        self.assertEqual(cs1[0], "/Indexed")
        self.assertEqual(cs1[1][0], "/ICCBased")
        self.assertEqual(int(cs1[2]), 31)
        self.assertEqual(int(out_im1["/Width"]), 240)
        self.assertEqual(int(out_im1["/Height"]), 160)
        self.assertEqual(int(out_im1["/BitsPerComponent"]), 8)
        decoded_pil_1 = out_im1.decode_as_image()
        self.assertTrue(np.array_equal(np.asarray(decoded_pil_1.convert("RGB")), rgb_indexed_orig))

        # Image 2 stayed 24-bit [/ICCBased ref] with bit-identical pixels
        cs2 = out_im2["/ColorSpace"]
        self.assertIsInstance(cs2, ArrayObject)
        self.assertEqual(cs2[0], "/ICCBased")
        self.assertEqual(out_im2.get_data(), raw_bytes_2)

    def test_build_pdf_both_cleanup_dist_temp_files(self) -> None:
        import tempfile
        from scripts import build_pdf_both

        with tempfile.TemporaryDirectory() as tmpd:
            dist = Path(tmpd)
            keep_names = ("omni-lm-tutorial.pdf", "omni-lm-tutorial-en.pdf", ".build-cache-zh.json")
            temp_names = (
                "draft-zh.pdf",
                "draft-en.pdf",
                "printed-12345.pdf",
                "printed-en-12345.pdf",
                "validated-12345.pdf",
                "validated-en-12345.pdf",
                "combined.html",
                "combined_en.html",
            )
            for name in (*keep_names, *temp_names):
                (dist / name).write_bytes(b"stub")

            # Fast mode keeps draft-*.pdf while cleaning printed/validated/combined
            removed_fast = build_pdf_both.cleanup_dist_temp_files(dist, keep_drafts=True)
            self.assertEqual(
                {p.name for p in removed_fast},
                {
                    "printed-12345.pdf",
                    "printed-en-12345.pdf",
                    "validated-12345.pdf",
                    "validated-en-12345.pdf",
                    "combined.html",
                    "combined_en.html",
                },
            )
            self.assertTrue((dist / "draft-zh.pdf").is_file())
            self.assertTrue((dist / "draft-en.pdf").is_file())

            # Release mode cleans draft-*.pdf too while preserving final PDFs
            removed_release = build_pdf_both.cleanup_dist_temp_files(dist, keep_drafts=False)
            self.assertEqual({p.name for p in removed_release}, {"draft-zh.pdf", "draft-en.pdf"})
            for keep in keep_names:
                self.assertTrue((dist / keep).is_file())

    def test_rewrite_pdf_links_query_preservation_course_anchors_and_pages_routing(self) -> None:
        from html import unescape as html_unescape
        from urllib.parse import parse_qsl, urlsplit

        pages_base = build_pdf.PUBLISHED_PAGES_BASE
        ch_id_by_file = {"01_problem-definition.md": "ch-ch01"}

        # 1. English lab/sim links preserve non-embed/non-lang query params, strip embed=1/true & old lang, and merge lang=en
        en_html = (
            '<p>'
            '<a href="../assets/readme/lab/sim01_rate_mismatch.html?embed=1&amp;preset=duplex&amp;lang=zh#panel">Sim01</a> '
            '<a href="../assets/readme/lab/lab01_duplex.html?embed=true&amp;mode=fast&amp;seed=42">Lab01</a> '
            '<a href="../assets/readme/lab/lab02_codec.html?lang=en">Lab02</a> '
            '<a href="#course-labs">Course Labs Hash</a> '
            '<a href="../site_en/index.html#course-labs">Course Labs Index</a> '
            '<a href="../site_en/glossary.html#sec-a">EN Glossary</a> '
            '<code><a href="../assets/readme/lab/sim01_rate_mismatch.html?embed=1">Literal</a></code>'
            '</p>'
        )
        en_out = build_pdf._rewrite_pdf_links(
            en_html,
            ch_id_by_file,
            ch_anchor="ch-ch01",
            source_path=ROOT / "chapters_en" / "01_problem-definition.md",
            english=True,
        )
        en_hrefs = [html_unescape(m.group(1)) for m in re.finditer(r'href="([^"]+)"', en_out)]
        # Exclude the literal code link at the end
        self.assertEqual(en_hrefs[-1], "../assets/readme/lab/sim01_rate_mismatch.html?embed=1")

        sim01_url = urlsplit(en_hrefs[0])
        self.assertEqual(
            f"{sim01_url.scheme}://{sim01_url.netloc}{sim01_url.path}",
            f"{pages_base}assets/readme/lab/sim01_rate_mismatch.html",
        )
        self.assertEqual(parse_qsl(sim01_url.query), [("preset", "duplex"), ("lang", "en")])
        self.assertEqual(sim01_url.fragment, "panel")

        lab01_url = urlsplit(en_hrefs[1])
        self.assertEqual(parse_qsl(lab01_url.query), [("mode", "fast"), ("seed", "42"), ("lang", "en")])

        lab02_url = urlsplit(en_hrefs[2])
        self.assertEqual(parse_qsl(lab02_url.query), [("lang", "en")])

        # #course-* and ../site_en/index.html#course-* produce identical canonical Pages URLs
        self.assertEqual(en_hrefs[3], f"{pages_base}site_en/#course-labs")
        self.assertEqual(en_hrefs[4], f"{pages_base}site_en/#course-labs")
        self.assertEqual(en_hrefs[3], en_hrefs[4])
        # site_en/glossary.html routes to GitHub Pages (not repo blob)
        self.assertEqual(en_hrefs[5], f"{pages_base}site_en/glossary.html#sec-a")

        # 2. Chinese edition: strip embed=1 while keeping other query params, unify #course-* and route site/glossary.html
        zh_html = (
            '<p>'
            '<a href="../assets/readme/lab/sim01_rate_mismatch.html?embed=1&amp;preset=duplex">Sim01</a> '
            '<a href="#course-cases">Cases Hash</a> '
            '<a href="../site/index.html#course-cases">Cases Index</a> '
            '<a href="../site/glossary.html">Glossary</a>'
            '</p>'
        )
        zh_out = build_pdf._rewrite_pdf_links(
            zh_html,
            ch_id_by_file,
            ch_anchor="ch-ch01",
            source_path=ROOT / "chapters" / "01_problem-definition.md",
            english=False,
        )
        zh_hrefs = [html_unescape(m.group(1)) for m in re.finditer(r'href="([^"]+)"', zh_out)]
        zh_sim01 = urlsplit(zh_hrefs[0])
        self.assertEqual(parse_qsl(zh_sim01.query), [("preset", "duplex")])
        self.assertEqual(zh_hrefs[1], f"{pages_base}site/#course-cases")
        self.assertEqual(zh_hrefs[2], f"{pages_base}site/#course-cases")
        self.assertEqual(zh_hrefs[1], zh_hrefs[2])
        self.assertEqual(zh_hrefs[3], f"{pages_base}site/glossary.html")

    def test_protect_pdf_short_references_handles_nbsp_variants(self) -> None:
        # ZH: Sim\u00a003 and cross-tag wrapped <strong>\u00a0<code>48</code>\u00a0</strong>
        zh_html = (
            "<p>打开 Sim\u00a003 与第\u00a0<strong>\u00a0<code>48</code>\u00a0</strong>\u00a0帧对比。</p>"
        )
        zh_out = build_pdf.protect_pdf_short_references(zh_html, english=False)
        self.assertIn('<span class="tutorial-nowrap-ref">Sim\u00a003</span>', zh_out)
        self.assertIn(
            '<span class="tutorial-nowrap-ref">第\u00a0<strong>\u00a0<code>48</code>\u00a0</strong>\u00a0帧</span>',
            zh_out,
        )

        # EN: Sim\u00a012 wrapped; Lab\u00a03 wrapped; Lab\u00a03.\u00a0Overview heading NOT split by negative lookahead;
        # cross-tag Eq.\u00a0<strong>\u00a0<code>(2-1)</code>\u00a0</strong> wrapped.
        en_html = (
            "<p>Inspect Sim\u00a012 and Lab\u00a03 for audio sweeps, "
            "see Eq.\u00a0<strong>\u00a0<code>(2-1)</code>\u00a0</strong>, "
            "and heading Lab\u00a03.\u00a0Overview stays unwrapped.</p>"
        )
        en_out = build_pdf.protect_pdf_short_references(en_html, english=True)
        self.assertIn('<span class="tutorial-nowrap-ref">Sim\u00a012</span>', en_out)
        self.assertIn('<span class="tutorial-nowrap-ref">Lab\u00a03</span> for', en_out)
        self.assertIn(
            '<span class="tutorial-nowrap-ref">Eq.\u00a0<strong>\u00a0<code>(2-1)</code>\u00a0</strong></span>',
            en_out,
        )
        self.assertIn("heading Lab\u00a03.\u00a0Overview stays", en_out)

    def test_quality_check_pdf_min_pages_reads_manifest_floor(self) -> None:
        from scripts import quality_check_en

        manifest = load_manifest()
        floor = quality_floors(manifest)["pdf_min_pages"]
        if is_v3_active(manifest):
            vol_keys = active_volume_keys(manifest)
            min_expected = min(int(volume_pdf_gates(manifest, vk)["min_pages"]) for vk in vol_keys) if vol_keys else 30
        else:
            min_expected = 200 if active_architecture(manifest) else 950
        self.assertGreaterEqual(floor, min_expected)
        self.assertEqual(quality_check.EXPECTED_PDF_MIN_PAGES, floor)
        self.assertEqual(quality_check_en.EXPECTED_PDF_MIN_PAGES, floor)

    def test_svg_figure_references_not_mislinked_to_png_figures(self) -> None:
        """Teaching SVG figure labels (e.g. 图 4-SVG-1, Figure 4-SVG-1, Fig. 23-SVG1) must never mislink to #fig-N."""
        from scripts import shared_content_render as scr

        # 1. Direct shared_content_render.link_figure_references checks (ZH & EN)
        fig_map = {"4": "fig-4", "9": "fig-9", "23": "fig-23", "80b": "fig-80b"}

        zh_prose = (
            "<p>对比图 4-SVG-1 与图 9-SVG-2，再回到图 4、图 80b；"
            "链式引用图 4 与图 9-SVG-2 时仅图 4 链接。</p>"
        )
        zh_linked = scr.link_figure_references(zh_prose, fig_map, english=False)
        self.assertNotIn('href="#fig-4">图 4</a>-SVG-1', zh_linked)
        self.assertNotIn('href="#fig-9">图 9</a>-SVG-2', zh_linked)
        self.assertNotIn('href="#fig-4">4</a>-SVG-1', zh_linked)
        self.assertNotIn('href="#fig-9">9</a>-SVG-2', zh_linked)
        self.assertIn("图 4-SVG-1", zh_linked)
        self.assertIn("图 9-SVG-2", zh_linked)
        self.assertIn('<a class="fig-ref" href="#fig-4">图 4</a>', zh_linked)
        self.assertIn('<a class="fig-ref" href="#fig-80b">图 80b</a>', zh_linked)

        en_prose = (
            "<p>Inspect Figure 4-SVG-1 and Fig. 23-SVG1 alongside Figure 4, Fig. 23, and Figure 80b.</p>"
        )
        en_linked = scr.link_figure_references(en_prose, fig_map, english=True)
        self.assertNotIn('href="#fig-4">Figure 4</a>-SVG-1', en_linked)
        self.assertNotIn('href="#fig-23">Fig. 23</a>-SVG1', en_linked)
        self.assertNotIn('href="#fig-4">4</a>-SVG-1', en_linked)
        self.assertNotIn('href="#fig-23">23</a>-SVG1', en_linked)
        self.assertIn("Figure 4-SVG-1", en_linked)
        self.assertIn("Fig. 23-SVG1", en_linked)
        self.assertIn('<a class="fig-ref" href="#fig-4">Figure 4</a>', en_linked)
        self.assertIn('<a class="fig-ref" href="#fig-23">Fig. 23</a>', en_linked)
        self.assertIn('<a class="fig-ref" href="#fig-80b">Figure 80b</a>', en_linked)

        # 2. Integrated build_pdf.anchor_pdf_figures + link_figure_references checks (ZH & EN)
        zh_pdf_html = (
            '<p><img alt="图 4 RoPE 与 KV 增长" src="../figures/fig04_ch00_rope_kv_growth.png" /></p>\n'
            '<p><img alt="图 9 HTK 与 Slaney Mel" src="../figures/fig09_ch02_htk_vs_slaney_mel.png" /></p>\n'
            '<p><img alt="图 80b 声码器对照" src="../figures/fig80b_demo.png" /></p>\n'
            '<p><img alt="图 4-SVG-1 CTC 跳格规则" src="../figures/svg/svg_ch04_ctc_trellis_rules.svg" /></p>\n'
            '<p>参见图 4-SVG-1、图 9-SVG-2、图 4 以及图 80b。</p>'
        )
        zh_anchored, zh_map = build_pdf.anchor_pdf_figures(zh_pdf_html, english=False)
        self.assertEqual(zh_map.get("4"), "fig-4")
        self.assertEqual(zh_map.get("9"), "fig-9")
        self.assertEqual(zh_map.get("80b"), "fig-80b")
        self.assertIn('id="fig-svg_ch04_ctc_trellis_rules"', zh_anchored)
        zh_pdf_linked = scr.link_figure_references(zh_anchored, zh_map, english=False)
        self.assertNotIn('href="#fig-4">图 4</a>-SVG-1', zh_pdf_linked)
        self.assertNotIn('href="#fig-9">图 9</a>-SVG-2', zh_pdf_linked)
        self.assertIn('<a class="fig-ref" href="#fig-4">图 4</a>', zh_pdf_linked)
        self.assertIn('<a class="fig-ref" href="#fig-80b">图 80b</a>', zh_pdf_linked)

        en_pdf_html = (
            '<p><img alt="Figure 4 RoPE and KV growth" src="../figures_en/fig04_ch00_rope_kv_growth.png" /></p>\n'
            '<p><img alt="Figure 23 MoE active params" src="../figures_en/fig23_ch04_moe_active_params.png" /></p>\n'
            '<p><img alt="Figure 4-SVG-1 CTC trellis rules" src="../figures_en/svg/svg_ch04_ctc_trellis_rules.svg" /></p>\n'
            '<p>See Figure 4-SVG-1, Fig. 23-SVG1, Figure 4, and Fig. 23.</p>'
        )
        en_anchored, en_map = build_pdf.anchor_pdf_figures(en_pdf_html, english=True)
        self.assertEqual(en_map.get("4"), "fig-4")
        self.assertEqual(en_map.get("23"), "fig-23")
        en_pdf_linked = scr.link_figure_references(en_anchored, en_map, english=True)
        self.assertNotIn('href="#fig-4">Figure 4</a>-SVG-1', en_pdf_linked)
        self.assertNotIn('href="#fig-23">Fig. 23</a>-SVG1', en_pdf_linked)
        self.assertIn('<a class="fig-ref" href="#fig-4">Figure 4</a>', en_pdf_linked)
        self.assertIn('<a class="fig-ref" href="#fig-23">Fig. 23</a>', en_pdf_linked)


if __name__ == "__main__":
    unittest.main()
