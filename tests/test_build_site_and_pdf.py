"""Adversarial regression suite for Markdown/HTML helpers, static sites (ZH/EN), and PDF pure builders.

Locks in publication pipeline invariants from Rounds 1-5:
- Markdown/HTML boundaries (`scripts/build_markdown_helpers.py`), including R2-S07 blockquote lists.
- Site builders, responsive CSS, MathJax overflow/assistive containment, and `scripts/inline_layout.js`.
- Built `site/` and `site_en/` HTML structural, accessibility, audio, offline, anchor, and permission checks.
- PDF builder pure functions (`scripts/build_pdf.py`, `scripts/build_pdf_en.py`, `scripts/pdf_math.js`).
"""
from __future__ import annotations

from html.parser import HTMLParser
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import unittest

from scripts import build_markdown_helpers as md_helpers
from scripts import build_pdf, build_pdf_en, build_site, build_site_en
from scripts.manifest_utils import authored_chapters, authored_research, load_manifest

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
        if re.fullmatch(r"e\d{2}-\d{2}", elem_id):
            self.exercise_ids.add(elem_id)
        if t == "figure" and re.fullmatch(r"fig-\d+", elem_id):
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
        zh_sidebar = build_site.render_sidebar(manifest, "00_math-foundations.html", toc)
        en_sidebar = build_site_en.render_sidebar_en(manifest, "00_math-foundations.html", toc)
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
        # Mobile drawer collapse logic
        self.assertIn(".sidebar-drawer", js)
        self.assertIn("(max-width: 920px)", js)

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


class TestBuiltSitesHtmlInvariants(unittest.TestCase):
    """Whole-site invariant checks across all 31 ZH (`site/`) and 31 EN (`site_en/`) HTML files."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.manifest = load_manifest()
        cls.expected_page_count = len(authored_chapters(cls.manifest)) + len(authored_research(cls.manifest))
        cls.site_data: dict[str, dict[str, tuple[str, _AudioAndDomInspector]]] = {}
        for label, site_dir in (("zh", SITE_ZH), ("en", SITE_EN)):
            pages: dict[str, tuple[str, _AudioAndDomInspector]] = {}
            for html_file in sorted(site_dir.rglob("*.html")):
                rel = html_file.relative_to(site_dir).as_posix()
                raw = html_file.read_text(encoding="utf-8")
                inspector = _AudioAndDomInspector()
                inspector.feed(raw)
                inspector.close()
                pages[rel] = (raw, inspector)
            cls.site_data[label] = pages

    def test_both_sites_have_expected_page_counts_and_permissions(self) -> None:
        self.assertEqual(self.expected_page_count, 31)
        for label, site_dir in (("zh", SITE_ZH), ("en", SITE_EN)):
            with self.subTest(site=label):
                self.assertEqual(len(self.site_data[label]), 31)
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
            with self.subTest(site=label):
                # 102 inline chapter .audio-sample players + 8 Course Home A/B audition players = 110 per site
                self.assertEqual(total_audio, 110)
                self.assertEqual(chapter_audio_sample, 102)

    def test_exercise_and_figure_anchors_exact_parity(self) -> None:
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

        self.assertEqual(len(zh_ex), 331)
        self.assertEqual(len(en_ex), 331)
        self.assertEqual(zh_ex, en_ex)

        expected_figs = {f"fig-{i}" for i in range(143)}
        self.assertEqual(len(zh_figs), 143)
        self.assertEqual(len(en_figs), 143)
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


if __name__ == "__main__":
    unittest.main()
