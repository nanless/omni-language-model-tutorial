"""Permanent pedagogical & visual anti-regression guardrails (Wave F).

Locks in the book-wide quality invariants established across Waves A-E:
1. Zero orphaned manifest figures across both ZH (`chapters/`) and EN (`chapters_en/`).
2. All registered ZH + EN quantitative PNGs preserve ~160 DPI (`>= 150 DPI`) and strict
   opacity (no alpha channel or `tRNS` transparency): line/bar/scatter plots allow
   adaptive 256-color palette mode `P` (`dither=NONE`) or `RGB`, while continuous
   spectrogram/heatmap plots (`imshow`/`pcolormesh`/`contourf`, including
   `fig02/16/32/34/35/37/40/42/51/71/84/161`) MUST remain 24-bit opaque `RGB`;
   all ZH + EN concept PNGs MUST use 256-color palette mode `P`.
3. Zero >7-column Markdown tables across all authored ZH and EN chapters.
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
import tempfile
import unittest
from unittest import mock

from PIL import Image

from scripts.manifest_utils import (
    authored_figures,
    load_manifest,
    valid_figure_host_dirs,
    workflow_stage,
)
from scripts.portable_figure_report_checks import CONCEPT_CONTRACTS, QUANT_CONTRACTS
from scripts.quality_check import mask_fenced_code
from scripts.quant_style import RGB_EXEMPT_QUANT_PREFIXES

ROOT = Path(__file__).resolve().parent.parent
CHAPTERS_ZH = ROOT / "chapters"
CHAPTERS_EN = ROOT / "chapters_en"
EXERCISES_ZH = ROOT / "exercises"
EXERCISES_EN = ROOT / "exercises_en"
RESEARCH_ZH = ROOT / "codes" / "chapters" / "ch00" / "research"
RESEARCH_EN = ROOT / "codes" / "chapters" / "ch00" / "research_en"


def _active_chapter_folders() -> tuple[Path, ...]:
    if workflow_stage(load_manifest()) == "zh_rewrite":
        return (CHAPTERS_ZH,)
    return (CHAPTERS_ZH, CHAPTERS_EN)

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


def _collect_figure_host_md_paths(
    manifest: dict,
    *,
    root: Path = ROOT,
    english: bool = False,
) -> list[Path]:
    """Collect all Markdown files across ``manifest_utils.valid_figure_host_dirs(manifest)``."""
    seen: set[Path] = set()
    paths: list[Path] = []

    def _add(path: Path) -> None:
        if path.name.startswith("._"):
            return
        resolved = path.resolve()
        if resolved not in seen:
            seen.add(resolved)
            paths.append(path)

    for host_rel in valid_figure_host_dirs(manifest):
        norm = host_rel.strip("/")
        if not english:
            host_dir = root / norm
            if not host_dir.is_dir():
                continue
            for md in sorted(host_dir.glob("*.md")):
                if norm not in {"chapters", "exercises"} and (
                    md.name.endswith("_EN.md") or md.name.endswith("-en.md")
                ):
                    continue
                _add(md)
        else:
            if norm == "chapters":
                en_dir = root / "chapters_en"
                if en_dir.is_dir():
                    for md in sorted(en_dir.glob("*.md")):
                        _add(md)
            elif norm == "exercises":
                en_dir = root / "exercises_en"
                if en_dir.is_dir():
                    for md in sorted(en_dir.glob("*.md")):
                        _add(md)
            else:
                host_dir = root / norm
                if host_dir.is_dir():
                    for md in sorted(host_dir.glob("*.md")):
                        if md.name.endswith("_EN.md") or md.name.endswith("-en.md"):
                            _add(md)
                alt_en_dir = root / f"{norm}_en"
                if alt_en_dir.is_dir():
                    for md in sorted(alt_en_dir.glob("*.md")):
                        _add(md)
    return paths


class TestPedagogicalGuardrails(unittest.TestCase):
    """Cross-platform zero-GPU anti-regression guards for pedagogy, figures, CLI, and audio."""

    def test_zero_orphaned_manifest_figures_in_zh_and_en_chapters(self) -> None:
        from scripts.manifest_utils import quality_floors

        manifest = load_manifest()
        floors = quality_floors(manifest)
        figs = authored_figures(manifest)
        self.assertGreaterEqual(len(figs), floors["min_figures"])
        self.assertEqual(len(figs), len(QUANT_CONTRACTS) + len(CONCEPT_CONTRACTS))

        host_dirs = valid_figure_host_dirs(manifest)
        for required_dir in ("chapters/", "exercises/", "docs/extensions/", "ecosystem/"):
            self.assertIn(required_dir, host_dirs)

        zh_paths = _collect_figure_host_md_paths(manifest, root=ROOT, english=False)
        zh_corpus = "\n".join(p.read_text(encoding="utf-8") for p in zh_paths)
        orphan_zh = [f["file"] for f in figs if f["file"] not in zh_corpus]
        self.assertEqual(
            orphan_zh,
            [],
            f"Orphaned ZH figures not embedded across {host_dirs}: {orphan_zh}",
        )

        if workflow_stage(manifest) != "zh_rewrite":
            en_paths = _collect_figure_host_md_paths(manifest, root=ROOT, english=True)
            en_corpus = "\n".join(p.read_text(encoding="utf-8") for p in en_paths)
            orphan_en = [
                f["file"].replace("figures/", "figures_en/", 1)
                for f in figs
                if f["file"].replace("figures/", "figures_en/", 1) not in en_corpus
            ]
            self.assertEqual(
                orphan_en,
                [],
                f"Orphaned EN figures not embedded across {host_dirs}: {orphan_en}",
            )

    def test_valid_figure_host_dirs_covers_extensions_and_ecosystem_without_false_orphans(self) -> None:
        """Relocating legacy figures into docs/extensions/ or ecosystem/ must not trigger false orphans."""
        manifest = load_manifest()
        with tempfile.TemporaryDirectory() as tmpd:
            tmp = Path(tmpd)
            (tmp / "chapters").mkdir(parents=True)
            (tmp / "chapters_en").mkdir(parents=True)
            (tmp / "docs" / "extensions").mkdir(parents=True)
            (tmp / "ecosystem").mkdir(parents=True)

            (tmp / "chapters" / "01_ch.md").write_text("![](../figures/fig01_demo.png)\n", encoding="utf-8")
            (tmp / "chapters_en" / "01_ch.md").write_text("![](../figures_en/fig01_demo.png)\n", encoding="utf-8")
            (tmp / "docs" / "extensions" / "legacy.md").write_text(
                "![](../../figures/fig99_relocated.png)\n", encoding="utf-8"
            )
            (tmp / "docs" / "extensions" / "legacy_EN.md").write_text(
                "![](../../figures_en/fig99_relocated.png)\n", encoding="utf-8"
            )
            (tmp / "ecosystem" / "landscape.md").write_text(
                "![](../figures/fig100_eco.png)\n", encoding="utf-8"
            )
            (tmp / "ecosystem" / "landscape_EN.md").write_text(
                "![](../figures_en/fig100_eco.png)\n", encoding="utf-8"
            )

            zh_corpus = "\n".join(
                p.read_text(encoding="utf-8")
                for p in _collect_figure_host_md_paths(manifest, root=tmp, english=False)
            )
            en_corpus = "\n".join(
                p.read_text(encoding="utf-8")
                for p in _collect_figure_host_md_paths(manifest, root=tmp, english=True)
            )

            for fig_rel in ("figures/fig01_demo.png", "figures/fig99_relocated.png", "figures/fig100_eco.png"):
                self.assertIn(fig_rel, zh_corpus)
                self.assertIn(fig_rel.replace("figures/", "figures_en/", 1), en_corpus)
            self.assertNotIn("figures/fig999_truly_orphan.png", zh_corpus)
            self.assertNotIn("figures_en/fig999_truly_orphan.png", en_corpus)

    # Continuous spectrogram / heatmap quantitative figures (explicitly exempted
    # prefixes in quant_style.RGB_EXEMPT_QUANT_PREFIXES unioned with all imshow /
    # pcolormesh / contourf quantitative figures) that MUST stay 24-bit opaque RGB.
    CONTINUOUS_HEATMAP_QUANT_PREFIXES: frozenset[str] = RGB_EXEMPT_QUANT_PREFIXES | frozenset({
        "fig34_",
        "fig35_",
        "fig37_",
        "fig40_",
        "fig42_",
        "fig84_",
        "fig161_",
    })

    def _validate_png_color_and_dpi_contract(
        self,
        path: Path,
        *,
        label: str,
        kind: str,
    ) -> str:
        """Validate PNG color mode, strict opacity, and DPI for ``kind`` in {'quant_plot', 'quant_heatmap', 'concept'}."""
        with Image.open(path) as img:
            mode = img.mode
            # Strict opacity across all textbook PNGs: no alpha channel and no tRNS chunk.
            self.assertNotIn(
                mode,
                {"RGBA", "LA", "PA"},
                f"{label} must be strictly opaque without alpha channel (got mode={mode})",
            )
            self.assertNotIn(
                "transparency",
                img.info,
                f"{label} must be strictly opaque without PNG tRNS transparency metadata",
            )

            if kind == "concept":
                self.assertEqual(
                    mode,
                    "P",
                    f"Concept figure {label} must use 256-color palette mode P (got {mode})",
                )
                return mode

            dpi = img.info.get("dpi", (0.0, 0.0))
            min_dpi = min(float(dpi[0]), float(dpi[1]))
            max_dpi = max(float(dpi[0]), float(dpi[1]))
            self.assertTrue(
                150.0 <= min_dpi and max_dpi <= 170.0,
                f"Quant figure {label} must preserve ~160 DPI metadata (got {dpi})",
            )
            if kind == "quant_heatmap":
                self.assertEqual(
                    mode,
                    "RGB",
                    f"Continuous spectrogram/heatmap figure {label} must remain 24-bit opaque RGB to avoid banding (got {mode})",
                )
            elif kind == "quant_plot":
                self.assertIn(
                    mode,
                    {"P", "RGB"},
                    f"Line/bar/scatter quant figure {label} must be opaque P or RGB (got {mode})",
                )
            else:
                raise ValueError(f"Unknown figure contract kind: {kind!r}")
            return mode

    def test_quant_pngs_opaque_rgb_high_dpi_and_concept_pngs_palette_mode(self) -> None:
        """Enforce figure PNG color-mode, 160-DPI, and opacity rules (plus reverse violation checks).

        Contract:
        - Line/bar/scatter quantitative figures: opaque `P` (adaptive 256-color, `dither=NONE`)
          or `RGB`, preserving ~160 DPI (`150 <= dpi <= 170`) and zero alpha/`tRNS` transparency.
        - Continuous spectrogram/heatmap quantitative figures (`imshow`/`pcolormesh`/`contourf`,
          including `fig02/16/32/34/35/37/40/42/51/71/84/161`): MUST stay 24-bit opaque `RGB`
          at ~160 DPI so colormaps never band.
        - Concept diagrams: MUST use opaque 256-color palette mode `P`.
        """
        from scripts.manifest_utils import quality_floors

        manifest = load_manifest()
        floors = quality_floors(manifest)
        self.assertGreaterEqual(len(QUANT_CONTRACTS), floors["min_quant_reports"])
        self.assertGreater(len(CONCEPT_CONTRACTS), 0)
        self.assertEqual(len(QUANT_CONTRACTS) + len(CONCEPT_CONTRACTS), len(authored_figures(manifest)))
        for required_prefix in ("fig02_", "fig16_", "fig32_", "fig51_", "fig71_"):
            self.assertIn(required_prefix, self.CONTINUOUS_HEATMAP_QUANT_PREFIXES)

        heatmap_prefixes = tuple(sorted(self.CONTINUOUS_HEATMAP_QUANT_PREFIXES))
        heatmap_count = 0
        quant_palette_count = 0
        zh_only = workflow_stage(manifest) == "zh_rewrite"
        fig_folders = ("figures",) if zh_only else ("figures", "figures_en")

        for contract in QUANT_CONTRACTS:
            is_heatmap = contract.filename.startswith(heatmap_prefixes)
            if is_heatmap:
                heatmap_count += 1
            kind = "quant_heatmap" if is_heatmap else "quant_plot"
            modes_by_edition: dict[str, str] = {}
            for folder in fig_folders:
                path = ROOT / folder / contract.filename
                modes_by_edition[folder] = self._validate_png_color_and_dpi_contract(
                    path,
                    label=f"{folder}/{contract.filename}",
                    kind=kind,
                )
            if not zh_only:
                self.assertEqual(
                    modes_by_edition["figures"],
                    modes_by_edition["figures_en"],
                    f"ZH/EN color mode mismatch on {contract.filename}: {modes_by_edition}",
                )
            if not is_heatmap and modes_by_edition["figures"] == "P":
                quant_palette_count += 1

        self.assertGreaterEqual(
            heatmap_count,
            12,
            f"Expected >=12 exempted 24-bit RGB continuous heatmap figures, got {heatmap_count}",
        )
        self.assertGreaterEqual(
            quant_palette_count,
            75,
            f"Expected >=75 line/bar/scatter quant figures in 256-color P mode for PDF budget, got {quant_palette_count}",
        )

        for contract in CONCEPT_CONTRACTS:
            for folder in fig_folders:
                path = ROOT / folder / contract.filename
                self._validate_png_color_and_dpi_contract(
                    path,
                    label=f"{folder}/{contract.filename}",
                    kind="concept",
                )

        # Reverse / negative assertions: verify every violation class is caught immediately.
        with tempfile.TemporaryDirectory() as tmpd:
            tmp = Path(tmpd)

            # Violation 1: Continuous spectrogram/heatmap quantized to palette mode P -> must fail.
            bad_heatmap_p = tmp / "fig02_bad_palette.png"
            Image.new("RGB", (16, 16), (30, 80, 140)).quantize(colors=16).save(bad_heatmap_p, dpi=(160, 160))
            with self.assertRaises(AssertionError):
                self._validate_png_color_and_dpi_contract(bad_heatmap_p, label="fig02_bad", kind="quant_heatmap")

            # Violation 2: Quant plot saved as RGBA or P-with-tRNS transparency -> must fail.
            bad_rgba = tmp / "fig01_bad_rgba.png"
            Image.new("RGBA", (16, 16), (255, 255, 255, 200)).save(bad_rgba, dpi=(160, 160))
            with self.assertRaises(AssertionError):
                self._validate_png_color_and_dpi_contract(bad_rgba, label="fig01_rgba", kind="quant_plot")

            bad_trns_p = tmp / "fig01_bad_trns.png"
            pal_img = Image.new("P", (16, 16), 0)
            pal_img.putpalette([255, 255, 255] * 256)
            pal_img.save(bad_trns_p, dpi=(160, 160), transparency=0)
            with self.assertRaises(AssertionError):
                self._validate_png_color_and_dpi_contract(bad_trns_p, label="fig01_trns", kind="quant_plot")

            # Violation 3: Quant plot missing 160 DPI metadata (e.g. 72 DPI or dropped pHYs) -> must fail.
            bad_low_dpi = tmp / "fig01_bad_dpi.png"
            Image.new("RGB", (16, 16), (255, 255, 255)).quantize(colors=8).save(bad_low_dpi, dpi=(72, 72))
            with self.assertRaises(AssertionError):
                self._validate_png_color_and_dpi_contract(bad_low_dpi, label="fig01_dpi", kind="quant_plot")

            # Violation 4: Concept figure saved as 24-bit RGB instead of 256-color P -> must fail.
            bad_concept_rgb = tmp / "fig88_bad_rgb.png"
            Image.new("RGB", (16, 16), (250, 248, 243)).save(bad_concept_rgb, dpi=(160, 160))
            with self.assertRaises(AssertionError):
                self._validate_png_color_and_dpi_contract(bad_concept_rgb, label="fig88_rgb", kind="concept")

    def test_zero_overly_wide_tables_across_all_52_chapters(self) -> None:
        wide_hits: list[tuple[str, int]] = []
        for folder in _active_chapter_folders():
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
        folders = (
            (CHAPTERS_ZH, RESEARCH_ZH)
            if workflow_stage(load_manifest()) == "zh_rewrite"
            else (CHAPTERS_ZH, CHAPTERS_EN, RESEARCH_ZH, RESEARCH_EN)
        )
        for folder in folders:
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
        self.assertGreaterEqual(len(runners), 23)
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
        if workflow_stage(load_manifest()) == "zh_rewrite":
            self.skipTest("EN browser-lab ?lang=en sync check deferred during zh_rewrite stage")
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

    def test_zero_pdf_unrendered_math_in_all_52_zh_and_en_chapters(self) -> None:
        from html import unescape
        from scripts import build_pdf

        hits: list[tuple[str, str]] = []
        for folder in _active_chapter_folders():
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

    def test_zero_mathjax_text_mode_backslash_escapes_in_all_52_chapters(self) -> None:
        from scripts import build_pdf

        text_brace_re = re.compile(r"\\text\{([^{}]*)\}")
        bad_escapes: list[tuple[str, str]] = []
        for folder in _active_chapter_folders():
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
        self.assertGreaterEqual(len(auds), 18)
        for script in auds:
            mod = ".".join(script.relative_to(ROOT).with_suffix("").parts)
            with self.subTest(audio_generator=mod):
                rc, out = _capture_main(mod, ["--guide"])
                self.assertEqual(rc, 0, f"{mod} --guide failed with rc={rc}")
                self.assertGreaterEqual(len(out.strip()), 40, f"{mod} --guide output too short: {out!r}")

    def test_zero_worked_example_clone_declarations_in_all_52_chapters(self) -> None:
        """Forbid main-text worked examples from declaring parameter cloning with end-of-chapter exercises."""
        clone_re = re.compile(
            r"(?:"
            r"与练习\s*`?E\d{2}-\d{2}`?\s*数值完全一致"
            r"|严格对应实验\s*`?E\d{2}-\d{2}`?"
            r"|identical\s+numbers\s+to\s+(?:Exercise|Experiment)\s*`?E\d{2}-\d{2}`?"
            r"|strictly\s+corresponding\s+to\s+(?:Exercise|Experiment)\s*`?E\d{2}-\d{2}`?"
            r"|matching\s+experiments?\s*`?E\d{2}-\d{2}`?"
            r")",
            re.IGNORECASE,
        )
        hits: list[tuple[str, int, str]] = []
        for folder in _active_chapter_folders():
            for path in sorted(folder.glob("*.md")):
                masked = mask_fenced_code(path.read_text(encoding="utf-8"))
                for idx, line in enumerate(masked.splitlines(), start=1):
                    if clone_re.search(line):
                        hits.append((f"{folder.name}/{path.name}", idx, line.strip()[:100]))
        self.assertEqual(
            hits,
            [],
            f"Worked examples must not reuse or declare identical parameters to exercises: {hits}",
        )


if __name__ == "__main__":
    unittest.main()
