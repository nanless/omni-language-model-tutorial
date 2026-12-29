"""Portable (.venv/CI zero-extra-dependency, cross-OS deterministic) regression tests for Batch 0 open-compact PDF layout.

Uses ONLY Python stdlib + locked ``pypdf`` and ``fontTools`` (from ``requirements.txt``) — zero ``pypdfium2``
or unpinned third-party packages, and zero reliance on host-installed CJK or OS-specific system fonts.
Covers:
1. Scoped DOM short-lead vs multi-line paragraph tagging and zero bleed onto normal chapters/details.
2. CSS cascade/specificity fragmentation & typography resolution across screen and ``@media print``.
3. Pure-``pypdf`` PDF/UA ``/Details``/``/Summary`` structure normalization & coordinate geometry.
4. Cross-OS portable WOFF fixture font normalization (``USE_TYPO_METRICS``, cover/colophon glyph coverage,
   Windows ``(3, 1)`` cmap/name records) and unprivileged Windows ``os.symlink`` fallback staging.
5. Live headless Chrome/Chromium ``--export-tagged-pdf`` + ``postprocess_and_validate_pdf`` before/after
   verification of blank-page elimination, spillover-page reduction, orphan-lead binding, and inner
   heading font-size hierarchy using repo-bundled WOFF fonts normalized with ``USE_TYPO_METRICS`` so
   Ubuntu, macOS, and Windows GitHub Actions runners produce deterministic pagination and pass every
   production ``validate_pdf_pages`` / ``validate_pdf_structure_tags`` gate.
"""
from __future__ import annotations

import io
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
import unittest
from unittest.mock import patch

from fontTools.ttLib import TTFont
from pypdf import PdfReader, PdfWriter
from pypdf.generic import ArrayObject, DecodedStreamObject, DictionaryObject, NameObject, NumberObject

from scripts import build_pdf, build_site

ROOT = Path(__file__).resolve().parents[1]
VENDOR_MATHJAX_DIR = ROOT / "scripts" / "vendor" / "mathjax-3.2.2"
VENDOR_WOFF_DIR = VENDOR_MATHJAX_DIR / "output" / "chtml" / "fonts" / "woff-v2"

# A4 geometry in physical PDF points (1 pt = 1/72 inch); @page margin in PDF_CSS is 16mm = 45.354 pt.
A4_WIDTH_PT = 595.2756
A4_HEIGHT_PT = 841.8898
PAGE_MARGIN_PT = 16.0 * 72.0 / 25.4  # 45.3543 pt
PRINTABLE_HEIGHT_PT = A4_HEIGHT_PT - 2.0 * PAGE_MARGIN_PT  # 751.1811 pt

PORTABLE_FIXTURE_EXTRA_CSS = """
@font-face {
  font-family: "OmniPortableSans";
  src: url("../fonts/sans-reg.woff") format("woff");
  font-weight: 400;
  font-style: normal;
}
@font-face {
  font-family: "OmniPortableSans";
  src: url("../fonts/sans-bold.woff") format("woff");
  font-weight: 700;
  font-style: normal;
}
@font-face {
  font-family: "OmniPortableMono";
  src: url("../fonts/mono-reg.woff") format("woff");
  font-weight: 400;
  font-style: normal;
}
body, h1, h2, h3, h4, p, li, td, th, summary, details, blockquote,
.cover, .cover *, .toc-page, .toc-page *, .book-end {
  font-family: "OmniPortableSans" !important;
  font-kerning: none;
  font-synthesis: none;
}
body {
  font-size: 15.5px;
  line-height: 1.62;
}
code, pre, .tutorial-exercise-id {
  font-family: "OmniPortableMono" !important;
  font-synthesis: none;
}
mjx-container[jax="SVG"] svg text {
  font-family: "OmniPortableSans" !important;
}
"""


def _iter_chrome_candidates() -> list[str]:
    """Return candidate Chrome/Chromium/Edge executables across Linux, macOS, and Windows."""
    seen: set[str] = set()
    candidates: list[str] = []

    def _add(path_str: str | None) -> None:
        if path_str and path_str not in seen:
            seen.add(path_str)
            candidates.append(path_str)

    env_bin = os.environ.get("CHROME_BIN")
    if env_bin:
        _add(env_bin)
    try:
        _add(build_pdf.find_chrome())
    except (SystemExit, OSError):
        pass
    for name in ("google-chrome", "chromium", "chromium-browser", "chrome", "msedge"):
        _add(shutil.which(name))
    if os.name == "nt":
        for env_key, default_root in (
            ("ProgramFiles", r"C:\Program Files"),
            ("ProgramFiles(x86)", r"C:\Program Files (x86)"),
            ("LocalAppData", ""),
        ):
            base = os.environ.get(env_key, default_root)
            if not base:
                continue
            for rel in (
                r"Google\Chrome\Application\chrome.exe",
                r"Microsoft\Edge\Application\msedge.exe",
            ):
                _add(str(Path(base) / rel))
    return candidates


def _probe_runnable_chrome() -> str | None:
    """Return a Chrome/Chromium binary path if accessible and runnable in the current environment."""
    for chrome in _iter_chrome_candidates():
        try:
            if not Path(chrome).is_file():
                continue
        except OSError:
            continue
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            html_p = Path(td) / "probe.html"
            pdf_p = Path(td) / "probe.pdf"
            prof_p = Path(td) / "prof"
            prof_p.mkdir()
            html_p.write_text("<!doctype html><html><body><p>ok</p></body></html>", encoding="utf-8")
            cmd = [
                chrome,
                "--headless=new",
                "--no-sandbox",
                "--disable-gpu",
                "--no-first-run",
                "--no-default-browser-check",
                "--no-pdf-header-footer",
                f"--user-data-dir={prof_p}",
                f"--print-to-pdf={pdf_p}",
                html_p.resolve().as_uri(),
            ]
            try:
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=25)
            except (OSError, subprocess.SubprocessError):
                continue
            if proc.returncode == 0 and pdf_p.is_file() and pdf_p.stat().st_size > 200:
                return chrome
    return None


def _print_pdf_with_chrome_portable(
    chrome_bin: str,
    html_path: Path,
    pdf_path: Path,
    *,
    timeout_sec: int = 120,
) -> None:
    """Run headless Chrome with production tagged-PDF flags and Windows-safe temp/pipe cleanup."""
    with tempfile.TemporaryDirectory(prefix="chrome-pdf-profile-", ignore_cleanup_errors=True) as udd:
        cmd = [
            chrome_bin,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--no-first-run",
            "--no-default-browser-check",
            "--allow-file-access-from-files",
            f"--user-data-dir={udd}",
            "--no-pdf-header-footer",
            "--export-tagged-pdf",
            "--timeout=1500000",
            "--virtual-time-budget=120000",
            f"--print-to-pdf={pdf_path}",
            html_path.resolve().as_uri(),
        ]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        start = time.monotonic()
        last_size = -1
        stable_since: float | None = None
        try:
            while True:
                rc = proc.poll()
                if rc is not None:
                    if rc != 0:
                        err = (proc.stderr.read() if proc.stderr else b"").decode("utf-8", "replace")
                        raise RuntimeError(f"Chrome exited with {rc}: {err[:500]}")
                    break
                if pdf_path.is_file():
                    size = pdf_path.stat().st_size
                    if size > 1024 and size == last_size:
                        if stable_since is None:
                            stable_since = time.monotonic()
                        elif time.monotonic() - stable_since >= 8.0:
                            proc.terminate()
                            try:
                                proc.wait(timeout=5)
                            except subprocess.TimeoutExpired:
                                proc.kill()
                                proc.wait(timeout=5)
                            break
                    else:
                        last_size = size
                        stable_since = None
                if time.monotonic() - start > timeout_sec:
                    proc.kill()
                    proc.wait(timeout=5)
                    raise TimeoutError(f"Chrome print-to-pdf timed out after {timeout_sec}s")
                time.sleep(0.25)
        finally:
            if proc.poll() is None:
                proc.kill()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
            if proc.stdout is not None:
                proc.stdout.close()
            if proc.stderr is not None:
                proc.stderr.close()
    if not pdf_path.is_file() or pdf_path.stat().st_size < 1024:
        raise RuntimeError("Chrome produced missing or empty PDF")
    with pdf_path.open("rb") as stream:
        if stream.read(5) != b"%PDF-":
            raise RuntimeError("Chrome output is not a PDF")
        stream.seek(-1024, os.SEEK_END)
        if not stream.read().rstrip().endswith(b"%%EOF"):
            raise RuntimeError("Chrome returned a truncated PDF")


def _materialize_portable_fixture_fonts(font_dir: Path) -> None:
    """Build OS-independent WOFF web fonts from repo-bundled MathJax WOFFs with unified vertical metrics.

    MathJax TeX WOFFs ship with ``hhea``/``OS/2`` ascender=30, descender=-30 for math baseline boxes,
    which yields 0-height HTML ``<a>`` bounding boxes if used raw as document body fonts. Setting
    explicit ``0.80 * upm`` / ``-0.20 * upm`` vertical metrics with ``USE_TYPO_METRICS`` (bit 7) and
    aliasing ``U+00B7``/``U+007C`` used in the cover banner guarantees 100% embedded glyph coverage
    and identical line metrics across FreeType (Linux), CoreText (macOS), and DirectWrite (Windows).
    """
    font_dir.mkdir(parents=True, exist_ok=True)
    specs = (
        ("MathJax_SansSerif-Regular.woff", "sans-reg.woff"),
        ("MathJax_SansSerif-Bold.woff", "sans-bold.woff"),
        ("MathJax_Typewriter-Regular.woff", "mono-reg.woff"),
    )
    for src_name, dst_name in specs:
        dst_path = font_dir / dst_name
        if dst_path.is_file():
            continue
        with TTFont(VENDOR_WOFF_DIR / src_name) as tt:
            tt.flavor = "woff"
            upm = int(tt["head"].unitsPerEm)
            asc = int(round(0.80 * upm))
            desc = int(round(0.20 * upm))
            tt["hhea"].ascent = asc
            tt["hhea"].descent = -desc
            tt["hhea"].lineGap = 0
            tt["OS/2"].sTypoAscender = asc
            tt["OS/2"].sTypoDescender = -desc
            tt["OS/2"].sTypoLineGap = 0
            tt["OS/2"].usWinAscent = asc
            tt["OS/2"].usWinDescent = desc
            tt["OS/2"].fsSelection |= 1 << 7  # USE_TYPO_METRICS
            dot_glyph: str | None = None
            bar_glyph: str | None = None
            for tbl in tt["cmap"].tables:
                if tbl.isUnicode():
                    dot_glyph = dot_glyph or tbl.cmap.get(0x22C5) or tbl.cmap.get(ord("."))
                    bar_glyph = bar_glyph or tbl.cmap.get(ord("|")) or tbl.cmap.get(ord("I"))
            for tbl in tt["cmap"].tables:
                if tbl.isUnicode():
                    if dot_glyph and 0x00B7 not in tbl.cmap:
                        tbl.cmap[0x00B7] = dot_glyph
                    if bar_glyph and 0x007C not in tbl.cmap:
                        tbl.cmap[0x007C] = bar_glyph
            tt.save(dst_path)


def _stage_vendor_scripts(work_dir: Path) -> None:
    """Expose ``../scripts/vendor/mathjax-3.2.2`` to staged HTML without requiring Windows symlink privilege."""
    scripts_link = work_dir / "scripts"
    if scripts_link.exists():
        return
    try:
        os.symlink(ROOT / "scripts", scripts_link, target_is_directory=True)
    except (OSError, NotImplementedError):
        dst_vendor = scripts_link / "vendor" / "mathjax-3.2.2"
        dst_vendor.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(VENDOR_MATHJAX_DIR, dst_vendor)


def _locate_text_spans(reader: PdfReader) -> list[tuple[int, float, float, str]]:
    """Return ``(1-based page_no, y_pt_from_bottom, rendered_font_pt, text)`` using pure ``pypdf``."""
    spans: list[tuple[int, float, float, str]] = []
    for p_idx, page in enumerate(reader.pages, 1):
        def _visitor(text: str, cm: list[float], tm: list[float], font_dict: dict, font_size: float) -> None:
            t = (text or "").strip()
            if not t:
                return
            sy_tm = abs(float(tm[3])) if tm else 1.0
            sy_cm = abs(float(cm[3])) if cm else 1.0
            y_pt = (float(tm[4]) * float(cm[1]) + float(tm[5]) * float(cm[3]) + float(cm[5])) if cm else float(tm[5])
            pt = float(font_size) * sy_tm * sy_cm
            spans.append((p_idx, y_pt, pt, t))

        page.extract_text(visitor_text=_visitor)
    return spans


def _page_printable_bottom_whitespace_pypdf(reader: PdfReader, page_no: int) -> float:
    """Compute bottom unused fraction of the A4 printable box on ``page_no`` (1-based) via pure ``pypdf``."""
    # Exclude running pagination header/footer artifacts stamped outside the printable margin box.
    page_spans = [
        s
        for s in _locate_text_spans(reader)
        if s[0] == page_no and PAGE_MARGIN_PT <= s[1] <= (PAGE_MARGIN_PT + PRINTABLE_HEIGHT_PT)
    ]
    if not page_spans:
        return 1.0
    # Subtract ~0.25 * font_pt descender allowance below the lowest text baseline on the page.
    lowest_ink_y = min(max(PAGE_MARGIN_PT, y_pt - 0.25 * font_pt) for (_p, y_pt, font_pt, _txt) in page_spans)
    unused_pt = max(0.0, lowest_ink_y - PAGE_MARGIN_PT)
    return min(1.0, unused_pt / PRINTABLE_HEIGHT_PT)


def _build_pre_batch0_legacy_css(current_css: str) -> str:
    """Strip Batch 0 open-compact rules to reconstruct pre-fix CSS for negative-control reproduction."""
    legacy = current_css
    for pattern in (
        r'\s*details\[data-pdf-mode="open-compact"\]::details-content\s*\{[^}]*\}',
        r'\s*details\[data-pdf-mode="open-compact"\]\s+h2,\s*details\[data-pdf-mode="open-compact"\]\s+h3,\s*details\[data-pdf-mode="open-compact"\]\s+h4\s*\{[^}]*\}',
        r'\s*details\[data-pdf-mode="open-compact"\]\s+p\.tutorial-compact-short-lead\s*\{[^}]*\}',
        r'\s*details\[data-pdf-mode="open-compact"\]\s*>\s*p:has\(\+\s*table\):not\(\.tutorial-short-lead\):not\(\.tutorial-compact-short-lead\)[^{]*\{[^}]*\}',
        r'\s*p:has\(\+\s*details\[data-pdf-mode="open-compact"\]\)\s*\{[^}]*\}',
    ):
        legacy = re.sub(pattern, "", legacy, flags=re.S)
    return legacy


def _flatten_css_rules(css_text: str, *, include_print: bool = True) -> list[tuple[str, dict[str, str]]]:
    """Extract ordered ``(selector, declarations)`` rules from ``PDF_CSS`` (including ``@media print``)."""
    cleaned = re.sub(r"/\*.*?\*/", "", css_text, flags=re.S)
    chunks: list[str] = []
    pos = 0
    for m in re.finditer(r"@media\s+print\s*\{", cleaned):
        chunks.append(cleaned[pos : m.start()])
        depth = 1
        i = m.end()
        while i < len(cleaned) and depth > 0:
            if cleaned[i] == "{":
                depth += 1
            elif cleaned[i] == "}":
                depth -= 1
            i += 1
        if include_print:
            chunks.append(cleaned[m.end() : i - 1])
        pos = i
    chunks.append(cleaned[pos:])

    rules: list[tuple[str, dict[str, str]]] = []
    for chunk in chunks:
        for rm in re.finditer(r"([^{}@]+)\{([^{}]*)\}", chunk):
            raw_sel_group = rm.group(1).strip()
            decls: dict[str, str] = {}
            for item in rm.group(2).split(";"):
                if ":" in item:
                    k, v = item.split(":", 1)
                    decls[k.strip().lower()] = v.strip()
            if not decls:
                continue
            # Split top-level comma-separated selectors (ignoring commas inside :is(...) / :has(...))
            depth = 0
            cur: list[str] = []
            for ch in raw_sel_group:
                if ch in "([":
                    depth += 1
                elif ch in ")]":
                    depth = max(0, depth - 1)
                if ch == "," and depth == 0:
                    sel = "".join(cur).strip()
                    if sel:
                        rules.append((sel, decls))
                    cur = []
                else:
                    cur.append(ch)
            tail = "".join(cur).strip()
            if tail:
                rules.append((tail, decls))
    return rules


class TestPhase2Batch0PdfCompact(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.runnable_chrome = _probe_runnable_chrome()

    def test_open_compact_short_lead_vs_long_methodology_dom_and_zero_normal_bleed(self) -> None:
        # 1. Real baseline chapters (no open-compact) must remain 100% byte-identical through force_open_pdf_details
        from scripts.manifest_utils import authored_chapters, load_manifest

        legacy_baseline_path = ROOT / "chapters/08_music-sfx-av-generation.md"
        if legacy_baseline_path.is_file():
            baseline_chapter_text = legacy_baseline_path.read_text(encoding="utf-8")
        else:
            baseline_chapter_text = ""
            for ch in authored_chapters(load_manifest(ROOT)):
                cand_path = ROOT / "chapters" / ch["file"]
                cand_text = cand_path.read_text(encoding="utf-8")
                if "open-compact" not in cand_text and "<details" in cand_text:
                    baseline_chapter_text = cand_text
                    break
            self.assertTrue(
                baseline_chapter_text,
                "Expected at least one authored chapter with normal <details> and no open-compact",
            )
        rendered_baseline = build_pdf.render_markdown(baseline_chapter_text)
        self.assertEqual(
            build_pdf.force_open_pdf_details(rendered_baseline),
            build_site.enhance_details(rendered_baseline, force_open=True, pdf_box_classes=True),
        )

        # 2. Normal exercise hint/solution <details> with bold table caption must NOT get tutorial-compact-short-lead
        normal_md = (
            "#### E01-01: Normal Disclosure\n\n"
            "<details>\n"
            "<summary>✅ Reference Answer</summary>\n\n"
            "**Table Caption:**\n\n"
            "| A | B |\n|---|---|\n| 1 | 2 |\n\n"
            "</details>\n"
        )
        normal_out = build_pdf.force_open_pdf_details(build_pdf.render_markdown(normal_md))
        self.assertNotIn("tutorial-compact-short-lead", normal_out)

        # 3. Inside open-compact: <=90-char bold/colon captions before table/pre/ol/ul get tutorial-compact-short-lead,
        #    whereas >90-char multi-line paragraphs before table/pre/ol/ul do NOT (preventing monolithic bricks).
        long_methodology = (
            "This multi-sentence methodology overview explains normalization rules, SNR buckets, "
            "confidence intervals, and dataset licensing gates across six evaluation tracks before "
            "listing individual benchmark rows:"
        )
        self.assertGreater(len(long_methodology), 120)
        compact_md = (
            '<details class="optional-deepdive" data-pdf-mode="open-compact">\n'
            "<summary>Extended Benchmark Breakdown</summary>\n\n"
            f"{long_methodology}\n\n"
            "| Track | Score |\n|---|---|\n| T07 | 96.4 |\n\n"
            "**Table T08: Compact Summary:**\n\n"
            "| Track | Score |\n|---|---|\n| T08 | 91.2 |\n\n"
            "Code configuration:\n\n"
            "```python\nx = 1\n```\n\n"
            "</details>\n"
        )
        compact_html = build_pdf.force_open_pdf_details(build_pdf.render_markdown(compact_md))
        self.assertIn(
            '<p class="tutorial-compact-short-lead"><strong>Table T08: Compact Summary:</strong></p>',
            compact_html,
        )
        self.assertIn('<p class="tutorial-compact-short-lead">Code configuration:</p>', compact_html)
        self.assertNotIn(f'tutorial-compact-short-lead">{long_methodology}', compact_html)

        # 4. Red-Team PoC #6 & #7: long <p> immediately followed by short <p><strong>Caption:</strong></p><table>,
        #    PLUS nested normal <details> inside open-compact (must neither truncate nor bleed into nested normal details)
        nested_raw = (
            '<details class="optional-deepdive" data-pdf-mode="open-compact" open>'
            "<summary>Outer Compact</summary>"
            f"<p>{long_methodology}</p>"
            "<p><strong>Adjacent Short Caption After Long Para:</strong></p>"
            "<table><tr><td>1</td></tr></table>"
            "<details open><summary>Inner Normal</summary>"
            "<p><strong>Inner Normal Caption:</strong></p><table><tr><td>2</td></tr></table>"
            "</details>"
            "<p><strong>Post-Nested Outer Caption:</strong></p><table><tr><td>3</td></tr></table>"
            "</details>"
        )
        nested_out = build_pdf.force_open_pdf_details(nested_raw)
        self.assertIn(
            '<p class="tutorial-compact-short-lead"><strong>Adjacent Short Caption After Long Para:</strong></p>',
            nested_out,
        )
        self.assertIn("<p><strong>Inner Normal Caption:</strong></p>", nested_out)
        self.assertIn(
            '<p class="tutorial-compact-short-lead"><strong>Post-Nested Outer Caption:</strong></p>',
            nested_out,
        )

    def test_open_compact_css_cascade_specificity_and_fragmentation_resolution(self) -> None:
        """Verify winning print-cascade CSS properties on open-compact vs normal details without a browser."""
        rules_now = dict(_flatten_css_rules(build_pdf.PDF_CSS, include_print=True))
        rules_pre = dict(_flatten_css_rules(_build_pre_batch0_legacy_css(build_pdf.PDF_CSS), include_print=True))

        # 1. Normal details > p:has(+ table) MUST still enforce break-inside: avoid & break-after: avoid
        self.assertEqual(rules_now["details > p:has(+ table)"]["break-inside"], "avoid")
        self.assertEqual(rules_now["details > p:has(+ table)"]["break-after"], "avoid")

        # 2. Long paragraph before table/ol/ul/pre inside open-compact had NO override pre-Batch-0,
        #    and now resolves to break-inside: auto & break-after: auto with strictly higher specificity than `details > p:has(+ table)`
        long_table_sel = (
            'details[data-pdf-mode="open-compact"] > p:has(+ table)'
            ":not(.tutorial-short-lead):not(.tutorial-compact-short-lead)"
        )
        long_pre_sel = (
            'details[data-pdf-mode="open-compact"] p:has(+ pre)'
            ":not(.tutorial-short-lead):not(.tutorial-compact-short-lead)"
        )
        self.assertNotIn(long_table_sel, rules_pre)
        self.assertEqual(rules_now[long_table_sel]["break-inside"], "auto")
        self.assertEqual(rules_now[long_table_sel]["page-break-inside"], "auto")
        self.assertEqual(rules_now[long_table_sel]["break-after"], "auto")
        self.assertEqual(rules_now[long_table_sel]["page-break-after"], "auto")
        self.assertEqual(rules_now[long_pre_sel]["break-inside"], "auto")
        self.assertEqual(rules_now[long_pre_sel]["break-after"], "auto")

        # 3. Short caption p.tutorial-compact-short-lead inside open-compact stays bound to its table/code/list
        short_sel = 'details[data-pdf-mode="open-compact"] p.tutorial-compact-short-lead'
        self.assertEqual(rules_now[short_sel]["break-inside"], "avoid")
        self.assertEqual(rules_now[short_sel]["break-after"], "avoid")

        # 4. Preceding outer lead p:has(+ details[data-pdf-mode="open-compact"]) prevents orphan lead
        #    WITHOUT setting break-inside: avoid (so 18-line outer paragraphs still break internally!)
        outer_sel = 'p:has(+ details[data-pdf-mode="open-compact"])'
        self.assertNotIn(outer_sel, rules_pre)
        self.assertEqual(rules_now[outer_sel]["break-after"], "avoid")
        self.assertEqual(rules_now[outer_sel]["page-break-after"], "avoid")
        self.assertNotIn("break-inside", rules_now[outer_sel])
        self.assertNotIn("page-break-inside", rules_now[outer_sel])

        # 5. Inner h2/h3/h4 (including headings promoted by PDF/UA sequential heading clamping) scale to 9.5pt
        for h_tag in ("h2", "h3", "h4"):
            h_sel = f'details[data-pdf-mode="open-compact"] {h_tag}'
            self.assertEqual(rules_now[h_sel]["font-size"], "9.5pt")
            self.assertEqual(rules_now[h_sel]["border-bottom"], "none")
            self.assertEqual(rules_now[h_sel]["break-after"], "avoid")

    def test_open_compact_pdfua_semantics_and_coordinate_whitespace_helpers_pure_pypdf(self) -> None:
        """Pure-pypdf test of /Details+/Summary PDF/UA normalization and A4 bottom-whitespace measurement."""
        writer = PdfWriter()
        font_dict = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }
        )
        font_ref = writer._add_object(font_dict)

        # Page 1: sparse page stopping high at y = 380pt (~44.5% bottom whitespace, simulating pre-fix brick push)
        # Page 2: well-filled compact page reaching y = 105pt (~7.9% bottom whitespace, simulating post-fix flow)
        p1 = writer.add_blank_page(width=A4_WIDTH_PT, height=A4_HEIGHT_PT)
        p2 = writer.add_blank_page(width=A4_WIDTH_PT, height=A4_HEIGHT_PT)
        for sp_idx, (pg, cmds) in enumerate(
            (
                (
                    p1,
                    "q 0.75 0 0 -0.75 42.75 796.54 cm "
                    "BT /F1 16 Tf 1 0 0 -1 0 555 Tm (Mainline paragraph before pushed block) Tj ET Q\n",
                ),
                (
                    p2,
                    "q 0.75 0 0 -0.75 42.75 796.54 cm "
                    "BT /F1 12 Tf 1 0 0 -1 0 20 Tm (Compact Summary 9pt) Tj ET "
                    "BT /F1 12.66 Tf 1 0 0 -1 0 48 Tm (Compact Inner Heading 9.5pt) Tj ET "
                    "BT /F1 12 Tf 1 0 0 -1 0 922 Tm (Compact paragraph near bottom margin) Tj ET Q\n",
                ),
            )
        ):
            pg[NameObject("/StructParents")] = NumberObject(sp_idx)
            pg[NameObject("/Resources")] = DictionaryObject(
                {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref})}
            )
            stream = DecodedStreamObject()
            stream.set_data(cmds.encode("ascii"))
            pg[NameObject("/Contents")] = writer._add_object(stream)

        # Build /StructTreeRoot containing non-standard /Details and /Summary roles emitted by Chromium
        doc_elem = DictionaryObject(
            {NameObject("/Type"): NameObject("/StructElem"), NameObject("/S"): NameObject("/Document")}
        )
        doc_ref = writer._add_object(doc_elem)
        det_elem = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/StructElem"),
                NameObject("/S"): NameObject("/Details"),
                NameObject("/P"): doc_ref,
            }
        )
        det_ref = writer._add_object(det_elem)
        sum_elem = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/StructElem"),
                NameObject("/S"): NameObject("/Summary"),
                NameObject("/P"): det_ref,
            }
        )
        sum_ref = writer._add_object(sum_elem)
        det_elem[NameObject("/K")] = ArrayObject([sum_ref])
        doc_elem[NameObject("/K")] = ArrayObject([det_ref])
        parent_tree = DictionaryObject(
            {NameObject("/Nums"): ArrayObject([NumberObject(0), ArrayObject([sum_ref])])}
        )
        st_root = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/StructTreeRoot"),
                NameObject("/K"): ArrayObject([doc_ref]),
                NameObject("/ParentTree"): writer._add_object(parent_tree),
                NameObject("/ParentTreeNextKey"): NumberObject(1),
            }
        )
        st_ref = writer._add_object(st_root)
        doc_elem[NameObject("/P")] = st_ref
        writer._root_object[NameObject("/StructTreeRoot")] = st_ref

        build_pdf.normalize_pdf_semantics(
            writer,
            outline=[],
            lang="en-US",
            creator_tool="scripts/build_pdf.py",
            default_title="Compact Unit Test",
        )
        buf = io.BytesIO()
        writer.write(buf)
        buf.seek(0)
        reader = PdfReader(buf)

        tag_stats = build_pdf.validate_pdf_structure_tags(reader, expected_formulas=0)
        self.assertTrue(tag_stats["has_xmp"])
        self.assertIn("/Details", tag_stats["role_map_keys"])
        self.assertIn("/Summary", tag_stats["role_map_keys"])

        ws_p1 = _page_printable_bottom_whitespace_pypdf(reader, 1)
        ws_p2 = _page_printable_bottom_whitespace_pypdf(reader, 2)
        self.assertGreater(ws_p1, 0.40)
        self.assertLess(ws_p2, 0.12)

        spans_p2 = [s for s in _locate_text_spans(reader) if s[0] == 2]
        sum_span = next(s for s in spans_p2 if "Compact Summary" in s[3])
        h_span = next(s for s in spans_p2 if "Compact Inner Heading" in s[3])
        self.assertAlmostEqual(sum_span[2], 9.0, places=2)
        self.assertAlmostEqual(h_span[2], 9.495, places=2)

    def test_portable_fixture_fonts_and_windows_no_symlink_fallback(self) -> None:
        """Verify repo-bundled WOFF fixture normalization and unprivileged Windows vendor staging."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            work = Path(td)
            font_dir = work / "fonts"
            _materialize_portable_fixture_fonts(font_dir)

            required_sans = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789.,:;!?()-+/=[]'\"&|%_#—–· "
            for fname, expected_weight in (("sans-reg.woff", 400), ("sans-bold.woff", 700)):
                with TTFont(font_dir / fname) as tt:
                    self.assertEqual(tt.flavor, "woff")
                    self.assertEqual(tt["OS/2"].usWeightClass, expected_weight)
                    self.assertTrue(bool(tt["OS/2"].fsSelection & (1 << 7)), "USE_TYPO_METRICS must be enabled")
                    self.assertEqual(tt["hhea"].ascent, 800)
                    self.assertEqual(tt["hhea"].descent, -200)
                    self.assertEqual(tt["OS/2"].sTypoAscender, 800)
                    self.assertEqual(tt["OS/2"].sTypoDescender, -200)
                    self.assertEqual(tt["OS/2"].usWinAscent, 800)
                    self.assertEqual(tt["OS/2"].usWinDescent, 200)
                    cmap = tt.getBestCmap() or {}
                    missing = [ch for ch in required_sans if ord(ch) not in cmap]
                    self.assertEqual(missing, [], f"{fname} missing cover/colophon glyphs: {missing}")

            with patch("os.symlink", side_effect=OSError("WinError 1314 simulated")):
                _stage_vendor_scripts(work)
            self.assertTrue((work / "scripts" / "vendor" / "mathjax-3.2.2" / "tex-svg.js").is_file())
            self.assertTrue(
                (work / "scripts" / "vendor" / "mathjax-3.2.2" / "sre" / "mathmaps" / "en.json").is_file()
            )

    def _render_synthetic_monograph(
        self,
        work_dir: Path,
        chapter_md: str,
        *,
        css_override: str | None = None,
        tag: str = "case",
    ) -> tuple[Path, PdfReader, int]:
        assert self.runnable_chrome is not None
        _materialize_portable_fixture_fonts(work_dir / "fonts")
        _stage_vendor_scripts(work_dir)

        tree_root = work_dir / f"tree_{tag}"
        chap_dir = tree_root / "chapters_en"
        chap_dir.mkdir(parents=True, exist_ok=True)
        (chap_dir / "01_compact_test.md").write_text(chapter_md, encoding="utf-8")
        manifest = {
            "schema_version": "1.0",
            "project_slug": "omni-language-model-tutorial",
            "phase": "bilingual_complete",
            "pdf_max_bytes": 52428800,
            "title_zh": "Batch 0 Compact Layout Test",
            "short_title_zh": "Compact Layout Test",
            "title_en": "Batch 0 Compact Layout Test",
            "short_title_en": "Compact Layout Test",
            "chapters": [
                {
                    "id": "ch01",
                    "topic_no": 1,
                    "file": "01_compact_test.md",
                    "html": "01_compact_test.html",
                    "title_zh": "Chapter 1 Compact Test",
                    "title_en": "Chapter 1 Compact Test",
                    "part_zh": "Part I",
                    "part_en": "Part I",
                    "authored": True,
                }
            ],
            "research_handbooks": [],
            "browser_labs": [],
            "figures": [],
        }

        stage_dir = work_dir / "stage"
        stage_dir.mkdir(exist_ok=True)

        orig_root = build_pdf.ROOT
        orig_css = build_pdf.PDF_CSS
        orig_resolve = build_pdf.resolve_volume_documents
        try:
            build_pdf.ROOT = tree_root
            build_pdf.resolve_volume_documents = (
                lambda m, volume=build_pdf.DEFAULT_PDF_VOLUME, *, english=False, root=tree_root: orig_resolve(
                    m, volume=volume, english=english, root=tree_root
                )
            )
            if css_override is not None:
                build_pdf.PDF_CSS = css_override
            html_text, outline = build_pdf.build_combined_html_for_edition(
                "2026-12-21",
                manifest,
                english=True,
                digest="b0cafefeed12",
                extra_css=PORTABLE_FIXTURE_EXTRA_CSS,
                volume="legacy",
            )
            identity = build_pdf.html_input_identity(html_text.encode("utf-8"))

            html_path = stage_dir / f"{tag}.html"
            raw_pdf = stage_dir / f"{tag}_raw.pdf"
            fin_pdf = stage_dir / f"{tag}_final.pdf"
            html_path.write_text(html_text, encoding="utf-8")

            _print_pdf_with_chrome_portable(self.runnable_chrome, html_path, raw_pdf, timeout_sec=120)
            stats = build_pdf.postprocess_and_validate_pdf(
                raw_pdf,
                fin_pdf,
                html_text=html_text,
                outline=outline,
                identity=identity,
                manifest=manifest,
                lang="en-US",
                creator_tool="scripts/build_pdf_en.py",
                expected_font_size=15.5,
                min_pages=1,
                volume="legacy",
            )
            return fin_pdf, PdfReader(io.BytesIO(fin_pdf.read_bytes())), int(stats["pages"]["pages"])
        finally:
            build_pdf.ROOT = orig_root
            build_pdf.PDF_CSS = orig_css
            build_pdf.resolve_volume_documents = orig_resolve

    def test_live_chromium_open_compact_eliminates_blank_page_orphan_lead_and_h4_inversion(self) -> None:
        if not self.runnable_chrome:
            self.skipTest("Headless Chrome/Chromium binary is inaccessible in this restricted sandbox")

        legacy_css = _build_pre_batch0_legacy_css(build_pdf.PDF_CSS)
        self.assertNotIn("::details-content", legacy_css)
        self.assertNotIn("tutorial-compact-short-lead", legacy_css)

        closing_tail = (
            "Closing monograph verification summary confirming deterministic cross-platform "
            "pagination, structural PDF/UA accessibility tags, and colophon placement."
        )

        # Case A sits dead-center in a 5-paragraph (150 pt) hysteresis window (na=13 in {11..15}):
        # short (<35% page width) 1-line steps never wrap across DPIs, and every glyph is embedded
        # from repo-bundled OmniPortableSans WOFFs with USE_TYPO_METRICS.
        filler_a = "\n\n".join(
            f"Deterministic single-line step {i:02d} for compact flow."
            for i in range(1, 14)
        )
        long_compact_para = "PARA_A_START " + " ".join(
            [
                "This multi-sentence benchmark methodology paragraph verifies hash deduplication, "
                "fixed temperature decoding, stratified SNR sampling, speaker balance, vocoder "
                "artifact isolation, and four-tier open-source license boundaries across tracks."
            ]
            * 11
        )
        row_cell = " ".join(
            [
                "Includes 24 kHz frontend alignment, reverberation decay control, streaming chunk "
                "size locking, fixed temperature decoding, and four-tier license verification."
            ]
            * 3
        )
        table_rows = "\n".join(f"| Track-Row-{r:02d} | {row_cell} |" for r in range(1, 9))
        md_case_a = (
            "# Chapter 1 Compact Layout Test\n\n"
            f"{filler_a}\n\n"
            '<details class="optional-deepdive" data-pdf-mode="open-compact">\n'
            "<summary>SUM_A: Long Methodology Paragraph Before Wide Benchmark Matrix</summary>\n\n"
            f"{long_compact_para}\n\n"
            "| Evaluation Track | Experimental Protocol and Confounder Control Details |\n|---|---|\n"
            f"{table_rows}\n\n"
            "</details>\n\n"
            f"{closing_tail}\n"
        )

        # Case B sits dead-center in a 3-paragraph (90 pt) hysteresis window (nb=21 in {20..22}):
        filler_b = "\n\n".join(
            f"Deterministic single-line step {i:02d} for compact flow."
            for i in range(1, 22)
        )
        inner_paras_b = "\n\n".join(
            f"Compact derivation step {k:02d}: verifies four-fold Hann overlap-add envelope unity."
            for k in range(1, 15)
        )
        md_case_b = (
            "# Chapter 1 Compact Layout Test\n\n"
            f"{filler_b}\n\n"
            "**OUTER_LEAD_B: Extended closed-form derivation and leaderboard drawer below:**\n\n"
            '<details class="optional-deepdive" data-pdf-mode="open-compact">\n'
            "<summary>SUM_B: Compact Variance Derivation Drawer</summary>\n\n"
            "#### H4_B Step 1: Closed-Form Uniform Quantization Variance\n\n"
            "$$\\sigma_e^2 = \\frac{\\Delta^2}{12} \\tag{1-1}$$\n\n"
            f"{inner_paras_b}\n\n"
            "</details>\n\n"
            f"{closing_tail}\n"
        )

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            work = Path(td)
            _pdf_a_before, reader_a_before, pages_a_before = self._render_synthetic_monograph(
                work, md_case_a, css_override=legacy_css, tag="case_a_before"
            )
            _pdf_a_after, reader_a_after, pages_a_after = self._render_synthetic_monograph(
                work, md_case_a, css_override=None, tag="case_a_after"
            )
            ws_before = _page_printable_bottom_whitespace_pypdf(reader_a_before, 3)
            ws_after = _page_printable_bottom_whitespace_pypdf(reader_a_after, 3)

            spans_a_pre = _locate_text_spans(reader_a_before)
            spans_a_post = _locate_text_spans(reader_a_after)
            sum_a_pre = [s for s in spans_a_pre if "SUM_A" in s[3]][-1]
            sum_a_post = [s for s in spans_a_post if "SUM_A" in s[3]][-1]

            self.assertEqual(sum_a_pre[0], 4, "Pre-fix monolithic brick pushed SUM_A off Page 3 onto Page 4")
            self.assertEqual(sum_a_post[0], 3, "Post-fix layout starts SUM_A naturally on Page 3")
            self.assertGreaterEqual(ws_before, 0.30, f"Expected pre-fix Page 3 blank jump >=30%, got {ws_before:.3f}")
            self.assertLess(ws_after, 0.15, f"Expected post-fix Page 3 whitespace <15%, got {ws_after:.3f}")
            self.assertLess(pages_a_after, pages_a_before, "Post-fix layout must eliminate spillover page")

            _pdf_b_before, reader_b_before, _ = self._render_synthetic_monograph(
                work, md_case_b, css_override=legacy_css, tag="case_b_before"
            )
            _pdf_b_after, reader_b_after, _ = self._render_synthetic_monograph(
                work, md_case_b, css_override=None, tag="case_b_after"
            )

            spans_before = _locate_text_spans(reader_b_before)
            spans_after = _locate_text_spans(reader_b_after)

            lead_b_pre = [s for s in spans_before if "OUTER_LEAD_B" in s[3]][-1]
            sum_b_pre = [s for s in spans_before if "SUM_B" in s[3]][-1]
            h4_b_pre = [s for s in spans_before if "H4_B" in s[3]][-1]
            self.assertLess(lead_b_pre[0], sum_b_pre[0], "Pre-fix negative control should strand OUTER_LEAD_B on prior page")
            self.assertGreater(h4_b_pre[2], 11.0, f"Pre-fix inner heading should be inverted (>11pt), got {h4_b_pre[2]:.2f}pt")

            lead_b_post = [s for s in spans_after if "OUTER_LEAD_B" in s[3]][-1]
            sum_b_post = [s for s in spans_after if "SUM_B" in s[3]][-1]
            h4_b_post = [s for s in spans_after if "H4_B" in s[3]][-1]

            self.assertEqual(
                lead_b_post[0],
                sum_b_post[0],
                f"OUTER_LEAD_B ({lead_b_post}) must stay on same page as SUM_B ({sum_b_post})",
            )
            self.assertGreater(lead_b_post[1], sum_b_post[1], "OUTER_LEAD_B must sit directly above SUM_B")
            self.assertLessEqual(
                h4_b_post[2],
                9.7,
                f"Inner heading inside open-compact must render at ~9.5pt (<=9.7pt), got {h4_b_post[2]:.2f}pt",
            )

            tag_stats = build_pdf.validate_pdf_structure_tags(reader_b_after, expected_formulas=1)
            self.assertEqual(tag_stats["formula_count"], 1)
            self.assertEqual(tag_stats["actual_text_count"], 1)
            self.assertTrue(tag_stats["has_xmp"])


if __name__ == "__main__":
    unittest.main()
