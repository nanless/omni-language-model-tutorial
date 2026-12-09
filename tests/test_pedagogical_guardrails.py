"""Permanent pedagogical & visual anti-regression guardrails (Wave F).

Locks in the book-wide quality invariants established across Waves A-E:
1. Zero orphaned manifest figures across both ZH (`chapters/`) and EN (`chapters_en/`).
2. All 91 ZH + 91 EN quantitative PNGs are compact opaque RGB at >= 150 DPI,
   and all 67 ZH + 67 EN concept PNGs use <= 256-color palette mode `P`.
3. Zero >7-column Markdown tables across all 25 ZH and 25 EN chapters.
4. Zero broken spaces inside Markdown HTTP(S) URLs across all chapters & handbooks.
5. Zero unidiomatic forbidden Chinese ML calques across ZH chapters & handbooks.
6. All 23 unified CLI runners support `--list` and `--list --lang en` (0 CJK).
7. All 18 deterministic audio generators support `--guide` listening walkthroughs.
"""
from __future__ import annotations

import contextlib
import importlib
import io
from pathlib import Path
import re
import sys
import unittest
from unittest import mock

from PIL import Image

from scripts.manifest_utils import authored_figures, load_manifest
from scripts.portable_figure_report_checks import CONCEPT_CONTRACTS, QUANT_CONTRACTS
from scripts.quality_check import mask_fenced_code

ROOT = Path(__file__).resolve().parent.parent
CHAPTERS_ZH = ROOT / "chapters"
CHAPTERS_EN = ROOT / "chapters_en"
RESEARCH_ZH = ROOT / "codes" / "chapters" / "ch00" / "research"
RESEARCH_EN = ROOT / "codes" / "chapters" / "ch00" / "research_en"

CJK_RE = re.compile(r"[\u4e00-\u9fff]")
TABLE_SEP_RE = re.compile(r"\|(?:\s*:?-{2,}:?\s*\|)+")
BROKEN_URL_SPACE_RE = re.compile(r"\]\((https?://[^)\n]*?\s+[^)\n]*?)\)")
OPTIONAL_MD_TITLE_RE = re.compile(r"^https?://\S+\s+[\"']")

FORBIDDEN_ZH_TERMS: tuple[str, ...] = (
    "词元",
    "分词器",
    "屋顶线",
    "预填充",
    "奖励黑客",
    "批大小",
    "反义采样",
    "曝光偏差",
)


def _capture_main(module_name: str, argv: list[str]) -> tuple[int, str]:
    mod = importlib.import_module(module_name)
    buf = io.StringIO()
    err_buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(err_buf):
        try:
            with mock.patch.object(sys, "argv", [module_name, *argv]):
                try:
                    rc = mod.main(argv)
                except TypeError:
                    rc = mod.main()
            code = int(rc) if isinstance(rc, int) else 0
        except SystemExit as exc:
            code = 0 if exc.code is None else (int(exc.code) if isinstance(exc.code, int) else 1)
    return code, buf.getvalue()


class TestPedagogicalGuardrails(unittest.TestCase):
    """Cross-platform zero-GPU anti-regression guards for pedagogy, figures, CLI, and audio."""

    def test_zero_orphaned_manifest_figures_in_zh_and_en_chapters(self) -> None:
        manifest = load_manifest()
        figs = authored_figures(manifest)
        self.assertEqual(len(figs), 158)

        zh_corpus = "\n".join(p.read_text(encoding="utf-8") for p in sorted(CHAPTERS_ZH.glob("*.md")))
        en_corpus = "\n".join(p.read_text(encoding="utf-8") for p in sorted(CHAPTERS_EN.glob("*.md")))

        orphan_zh = [f["file"] for f in figs if f["file"] not in zh_corpus]
        orphan_en = [
            f["file"].replace("figures/", "figures_en/", 1)
            for f in figs
            if f["file"].replace("figures/", "figures_en/", 1) not in en_corpus
        ]
        self.assertEqual(orphan_zh, [], f"Orphaned ZH figures not embedded in chapters/: {orphan_zh}")
        self.assertEqual(orphan_en, [], f"Orphaned EN figures not embedded in chapters_en/: {orphan_en}")

    def test_quant_pngs_opaque_rgb_high_dpi_and_concept_pngs_palette_mode(self) -> None:
        self.assertEqual(len(QUANT_CONTRACTS), 91)
        self.assertEqual(len(CONCEPT_CONTRACTS), 67)

        for contract in QUANT_CONTRACTS:
            for folder in ("figures", "figures_en"):
                path = ROOT / folder / contract.filename
                with Image.open(path) as img:
                    dpi = img.info.get("dpi", (0.0, 0.0))
                    self.assertEqual(
                        img.mode,
                        "RGB",
                        f"Quant figure {folder}/{contract.filename} must be opaque RGB (got {img.mode})",
                    )
                    self.assertGreaterEqual(
                        min(float(dpi[0]), float(dpi[1])),
                        150.0,
                        f"Quant figure {folder}/{contract.filename} DPI too low: {dpi}",
                    )

        for contract in CONCEPT_CONTRACTS:
            for folder in ("figures", "figures_en"):
                path = ROOT / folder / contract.filename
                with Image.open(path) as img:
                    self.assertEqual(
                        img.mode,
                        "P",
                        f"Concept figure {folder}/{contract.filename} must use 256-color palette mode P (got {img.mode})",
                    )

    def test_zero_overly_wide_tables_across_all_50_chapters(self) -> None:
        wide_hits: list[tuple[str, int]] = []
        for folder in (CHAPTERS_ZH, CHAPTERS_EN):
            for path in sorted(folder.glob("*.md")):
                masked = mask_fenced_code(path.read_text(encoding="utf-8"))
                for lineno, line in enumerate(masked.splitlines(), 1):
                    stripped = line.strip()
                    if stripped.startswith("|") and stripped.endswith("|") and TABLE_SEP_RE.fullmatch(stripped):
                        cols = stripped.count("|") - 1
                        if cols > 7:
                            wide_hits.append((f"{folder.name}/{path.name}:{lineno}", cols))
        self.assertEqual(wide_hits, [], f"Tables with >7 columns hurt readability/PDF scale: {wide_hits}")

    def test_zero_broken_url_spaces_across_chapters_and_handbooks(self) -> None:
        bad_urls: list[tuple[str, str]] = []
        for folder in (CHAPTERS_ZH, CHAPTERS_EN, RESEARCH_ZH, RESEARCH_EN):
            for path in sorted(folder.glob("*.md")):
                masked = mask_fenced_code(path.read_text(encoding="utf-8"))
                for match in BROKEN_URL_SPACE_RE.finditer(masked):
                    url_part = match.group(1)
                    if not OPTIONAL_MD_TITLE_RE.match(url_part):
                        bad_urls.append((f"{folder.relative_to(ROOT).as_posix()}/{path.name}", url_part[:80]))
        self.assertEqual(bad_urls, [], f"Broken spaces inside Markdown URLs: {bad_urls}")

    def test_zero_forbidden_unidiomatic_zh_terms_in_chapters_and_handbooks(self) -> None:
        hits: list[tuple[str, str, str]] = []
        for folder in (CHAPTERS_ZH, RESEARCH_ZH):
            for path in sorted(folder.glob("*.md")):
                masked = mask_fenced_code(path.read_text(encoding="utf-8"))
                lines = masked.splitlines()
                for term in FORBIDDEN_ZH_TERMS:
                    for match in re.finditer(re.escape(term), masked):
                        lineno = masked.count("\n", 0, match.start()) + 1
                        snippet = lines[lineno - 1].strip()[:80]
                        hits.append((f"{folder.relative_to(ROOT).as_posix()}/{path.name}:{lineno}", term, snippet))
        self.assertEqual(hits, [], f"Forbidden unidiomatic ZH terms found: {hits[:10]}")

    def test_all_23_cli_runners_support_list_and_zero_cjk_english_mode(self) -> None:
        chapters_root = ROOT / "codes" / "chapters"
        runners = [
            chapters_root / "ch00" / "chapter00_exercises.py",
            *sorted(chapters_root.glob("ch*/chapter*_experiments.py")),
            *sorted(chapters_root.glob("appendix_*/verify_*.py")),
        ]
        self.assertEqual(len(runners), 23)
        for runner in runners:
            mod = ".".join(runner.relative_to(ROOT).with_suffix("").parts)
            with self.subTest(runner=mod):
                rc_zh, out_zh = _capture_main(mod, ["--list"])
                self.assertEqual(rc_zh, 0, f"{mod} --list failed with rc={rc_zh}")
                self.assertGreater(len(out_zh.strip()), 20, f"{mod} --list produced empty output")

                rc_en, out_en = _capture_main(mod, ["--list", "--lang", "en"])
                self.assertEqual(rc_en, 0, f"{mod} --list --lang en failed with rc={rc_en}")
                self.assertGreater(len(out_en.strip()), 20, f"{mod} --list --lang en produced empty output")
                cjk_match = CJK_RE.search(out_en)
                self.assertIsNone(
                    cjk_match,
                    f"CJK leak in `{mod} --list --lang en`: {out_en[max(0, cjk_match.start() - 20):cjk_match.end() + 20]!r}"
                    if cjk_match
                    else "",
                )

    def test_all_en_markdown_browser_lab_links_include_lang_en(self) -> None:
        lab_link_re = re.compile(r"\]\(([^)\n]*assets/readme/lab/lab0[1-6]_[^)\n]*\.html(?:\?[^)\n]*)?)\)")
        en_docs = [
            ROOT / "README_EN.md",
            *sorted(CHAPTERS_EN.glob("*.md")),
            *sorted(RESEARCH_EN.glob("*.md")),
        ]
        missing_query: list[tuple[str, str]] = []
        for path in en_docs:
            masked = mask_fenced_code(path.read_text(encoding="utf-8"))
            for match in lab_link_re.finditer(masked):
                url = match.group(1)
                if "lang=en" not in url:
                    missing_query.append((path.relative_to(ROOT).as_posix(), url))
        self.assertEqual(missing_query, [], f"EN docs linking browser labs without ?lang=en: {missing_query}")

    def test_all_zh_tex_cjk_annotations_registered_in_pdf_math_js(self) -> None:
        from scripts import build_pdf

        js = (ROOT / "scripts" / "pdf_math.js").read_text(encoding="utf-8")
        m_el = re.search(r"englishLabels\s*=\s*\{(.*?)\n\};", js, re.S)
        self.assertIsNotNone(m_el, "Missing englishLabels table in scripts/pdf_math.js")
        known = set(re.findall(r'"([^"]+)"\s*:', m_el.group(1)))

        unregistered: list[tuple[str, str]] = []
        for path in sorted(CHAPTERS_ZH.glob("*.md")):
            body = build_pdf.render_markdown(path.read_text(encoding="utf-8"))
            doc = f"<!doctype html><html><head><title>T</title></head><body>{body}</body></html>"
            sources = build_pdf.pdf_math_sources(build_pdf.label_pdf_math_sources(doc))
            for item in sources:
                tex = item["tex"]
                for han_m in re.finditer(r"[\u4e00-\u9fff]+(?:\s+[\u4e00-\u9fff]+)*", tex):
                    phrase = re.sub(r"\s+", "", han_m.group(0))
                    if phrase not in known:
                        unregistered.append((path.name, phrase))
        self.assertEqual(
            unregistered,
            [],
            f"Unregistered CJK TeX annotations missing from scripts/pdf_math.js englishLabels: {unregistered[:10]}",
        )

    def test_zero_pdf_unrendered_math_in_all_50_zh_and_en_chapters(self) -> None:
        from html import unescape
        from scripts import build_pdf

        hits: list[tuple[str, str]] = []
        for folder in (CHAPTERS_ZH, CHAPTERS_EN):
            for path in sorted(folder.glob("*.md")):
                body = build_pdf.render_markdown(path.read_text(encoding="utf-8"))
                doc = f"<!doctype html><html><head><title>T</title></head><body>{body}</body></html>"
                labeled = build_pdf.label_pdf_math_sources(doc)
                no_math = re.sub(
                    r'<span\s+data-pdf-math-id="\d+"[^>]*>.*?</span>',
                    " ",
                    labeled,
                    flags=re.S,
                )
                no_math = re.sub(
                    r"<(?:script|style)\b[^>]*>.*?</(?:script|style)>",
                    " ",
                    no_math,
                    flags=re.S | re.I,
                )
                text = unescape(re.sub(r"<[^>]+>", " ", no_math))
                for chunk in text.splitlines():
                    c = chunk.strip()
                    if c and build_pdf.contains_unrendered_math(c):
                        hits.append((f"{folder.name}/{path.name}", c[:100]))
        self.assertEqual(hits, [], f"PDF unrendered-math traces found in rendered chapter text: {hits[:10]}")

    def test_zero_mathjax_text_mode_backslash_escapes_in_all_50_chapters(self) -> None:
        from scripts import build_pdf

        text_brace_re = re.compile(r"\\text\{([^{}]*)\}")
        bad_escapes: list[tuple[str, str]] = []
        for folder in (CHAPTERS_ZH, CHAPTERS_EN):
            for path in sorted(folder.glob("*.md")):
                body = build_pdf.render_markdown(path.read_text(encoding="utf-8"))
                doc = f"<!doctype html><html><head><title>T</title></head><body>{body}</body></html>"
                for item in build_pdf.pdf_math_sources(build_pdf.label_pdf_math_sources(doc)):
                    for m in text_brace_re.finditer(item["tex"]):
                        inner = m.group(1)
                        if r"\&" in inner or r"\_" in inner:
                            bad_escapes.append((f"{folder.name}/{path.name}", m.group(0)))
        self.assertEqual(
            bad_escapes,
            [],
            f"MathJax text-mode literal \\& or \\_ inside \\text{{...}}: {bad_escapes[:10]}",
        )

    def test_all_18_audio_generators_support_listening_guide(self) -> None:
        auds = sorted((ROOT / "codes" / "chapters").glob("ch*/examples/generate_ch*_audio.py"))
        self.assertEqual(len(auds), 18)
        for script in auds:
            mod = ".".join(script.relative_to(ROOT).with_suffix("").parts)
            with self.subTest(audio_generator=mod):
                rc, out = _capture_main(mod, ["--guide"])
                self.assertEqual(rc, 0, f"{mod} --guide failed with rc={rc}")
                self.assertGreaterEqual(len(out.strip()), 40, f"{mod} --guide output too short: {out!r}")


if __name__ == "__main__":
    unittest.main()
