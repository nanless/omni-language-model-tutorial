"""Unit & regression tests for scripts/verify_pdf_math_preflight.py (Batch 6 MathJax <merror> & double-script gate)."""
from __future__ import annotations

from pathlib import Path
import unittest

from scripts import build_pdf, manifest_utils, verify_pdf_math_preflight as vpm


class TestPdfMathPreflight(unittest.TestCase):
    """Fail-closed TeX double-subscript, brace, Chinese speech label, and vendored MathJax 3.2.2 Node tests."""

    def test_valid_primed_and_braced_formulas_pass(self) -> None:
        valid_formulas = [
            r"$\tau'_{\mathrm{mask},k}$",
            r"$$\tau'_{\mathrm{mask},k} = 1 - (1 - \tau'_{\mathrm{mask},k-1})(1 - \sigma_k) \tag{17-23}$$",
            r"$$\Delta\tau_{\mathrm{mask}} = \frac{1}{K}$$",
            r"$x_k'' + y''_k + \sum\limits_{i=1}^{N} a_i^2$",
            r"$\int_0^{\tau_{\mathrm{mask}}} f(t)\,dt + \mathbf{x}_{\tau_{\mathrm{mask}}}$",
            r"$\text{don't}^2 + \text{帧}$",
        ]
        for tex in valid_formulas:
            self.assertIsNone(vpm.find_tex_double_script(tex), f"Unexpected error on valid TeX: {tex}")

        labeled = build_pdf.label_pdf_math_sources(
            "<html><head></head><body>" + " ".join(valid_formulas) + "</body></html>",
            check_tex_syntax=True,
            check_han_labels=True,
        )
        sources = build_pdf.pdf_math_sources(labeled)
        vpm.validate_pdf_math_sources_tex(sources, check_han_labels=True)
        checked = vpm.verify_math_sources_with_mathjax_node(sources, require_node=True)
        self.assertEqual(checked, len(valid_formulas))

    def test_constructed_bad_double_scripts_and_unbalanced_braces_fail_closed(self) -> None:
        bad_formulas = [
            r"$\tau_{\mathrm{mask}}'_{\mathrm{mask},k}$",
            r"$$\Delta\tau_{\mathrm{mask}}_{\mathrm{mask}}$$",
            r"$\int_0^\tau_{\mathrm{mask}} f(t)\,dt$",
            r"$\mathbf{x}_\tau_{\mathrm{mask}}$",
            r"$x^2^3$",
            r"$x^2'$",
            r"$x'^2$",
            r"$x'_k'$",
            r"$x_{a}_{b}$",
            r"$\sum_{i=1}\limits_{j=1} x_{ij}$",
            r"$x_{a$",
            r"$x_{a}}$",
        ]
        for bad in bad_formulas:
            reason = vpm.find_tex_double_script(bad)
            self.assertIsNotNone(reason, f"Expected double-script/brace scanner to reject {bad!r}")
            with self.assertRaises(ValueError, msg=f"Expected validate_pdf_math_sources_tex to reject {bad!r}"):
                vpm.validate_pdf_math_sources_tex([{"id": "000001", "sha256": "0" * 64, "tex": bad}])

    def test_label_pdf_math_sources_fail_closed_integration_and_pdf_math_js_diagnostic(self) -> None:
        bad_doc = r"<html><head></head><body><p>$\tau_{\mathrm{mask}}'_{\mathrm{mask},k}$</p></body></html>"
        with self.assertRaises(ValueError):
            build_pdf.label_pdf_math_sources(bad_doc)

        unregistered_han_doc = r"<html><head></head><body><p>$x_{\text{未注册中文标签}}$</p></body></html>"
        with self.assertRaises(ValueError):
            build_pdf.label_pdf_math_sources(unregistered_han_doc, check_han_labels=True)

        pdf_math_js = (Path(build_pdf.ROOT) / "scripts" / "pdf_math.js").read_text(encoding="utf-8")
        self.assertIn("data-mjx-error", pdf_math_js)
        self.assertIn("Unknown or invalid TeX:", pdf_math_js)

    def test_unregistered_chinese_formula_label_fails_closed(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            vpm.validate_pdf_math_sources_tex(
                [{"id": "000001", "sha256": "0" * 64, "tex": r"$x_{\text{未注册中文标签}}$"}],
                check_han_labels=True,
            )
        self.assertIn("englishLabels", str(ctx.exception))

    def test_vendored_mathjax_node_catches_unknown_macro_and_double_subscript(self) -> None:
        self.assertIsNone(vpm.find_tex_double_script(r"$\bogusunknowncmd{x}$"))
        with self.assertRaises(ValueError) as ctx_macro:
            vpm.verify_math_sources_with_mathjax_node(
                [{"id": "000042", "sha256": "0" * 64, "tex": r"$\bogusunknowncmd{x}$"}],
                require_node=True,
            )
        self.assertIn("undefined control sequence", str(ctx_macro.exception).lower())

        with self.assertRaises(ValueError) as ctx_sub:
            vpm.verify_math_sources_with_mathjax_node(
                [{"id": "000043", "sha256": "0" * 64, "tex": r"$\tau_{\mathrm{mask}}'_{\mathrm{mask},k}$"}],
                require_node=True,
            )
        self.assertIn("double subscript", str(ctx_sub.exception).lower())

    def test_repo_markdown_tree_has_zero_tex_double_scripts(self) -> None:
        from scripts import verify_phase2_conservation as vpc

        total_spans, errors = vpm.scan_markdown_tree_math()
        # Also include standalone v2.0 exercise workbooks (exercises/ & exercises_en/) in the double-script scan
        root = Path(build_pdf.ROOT)
        for ex_dir in ("exercises", "exercises_en"):
            ex_root = root / ex_dir
            if ex_root.is_dir():
                for md in sorted(ex_root.glob("*.md")):
                    if md.name.startswith("._"):
                        continue
                    text = md.read_text(encoding="utf-8")
                    masked = vpc.mask_fenced_and_inline_code(text)
                    for m_start, m_end in build_pdf._math_ranges(masked):
                        total_spans += 1
                        tex = masked[m_start:m_end]
                        reason = vpm.find_tex_double_script(tex)
                        if reason:
                            errors.append(f"{md.relative_to(root).as_posix()}: {reason}: {tex!r}")
        self.assertGreater(total_spans, 10000)
        self.assertEqual(errors, [], f"Found invalid TeX spans in repo Markdown: {errors[:10]}")

    def test_batch6_print_css_chapter_tail_selectors_and_untouched_healthy_chapters(self) -> None:
        css = build_pdf.PDF_CSS
        manifest = manifest_utils.load_manifest()
        # Baseline contracts preserved (v2.0 uses 0.87em compact bib sizing)
        self.assertRegex(
            css,
            r"ol\.tutorial-bib-list,\s*ul\.tutorial-bib-list\s*\{\s*font-size:\s*0\.8[79]em;\s*line-height:\s*1\.40;\s*\}",
        )
        # Healthy borderline chapters stay untouched by direct bib overrides
        self.assertNotIn('html[lang="zh-CN"] section.chap[data-chapter-id="ch16"] .tutorial-bib-list', css)
        self.assertNotIn('html[lang="en"] section.chap[data-chapter-id="ch10"] .tutorial-bib-list', css)

        # Dynamically iterate active volume keys from book_manifest.json (3-vol v2.1 or 9-vol v3.0)
        active_vols = manifest_utils.active_volume_keys(manifest)
        self.assertGreater(len(active_vols), 0)
        for vol_key in active_vols:
            with self.subTest(active_volume=vol_key):
                self.assertIn(f".cover--{vol_key} .cover-ribbon", css)
                self.assertIn(f".cover--{vol_key} .cover-vol-title", css)

        # Verify all 9 v3.0 low-saturation hardcover cover palettes (.cover--vol0 .. .cover--vol8)
        v3_vols = list(manifest_utils.v3_architecture(manifest).get("pdf_volumes", {}).keys())
        self.assertEqual(len(v3_vols), 9)
        self.assertEqual(tuple(v3_vols), build_pdf.NINE_VOLUME_KEYS)
        seen_accents: set[str] = set()
        for idx, vol_key in enumerate(build_pdf.NINE_VOLUME_KEYS):
            short_cls = f".cover--vol{idx}"
            full_cls = f".cover--{vol_key}"
            spec = build_pdf.VOLUME_THEME_SPECS[vol_key]
            with self.subTest(v3_cover_palette=short_cls, volume_key=vol_key):
                self.assertIn(f"{short_cls} .cover-ribbon", css)
                self.assertIn(f"{short_cls} .cover-vol-title", css)
                self.assertIn(f"{full_cls} .cover-ribbon", css)
                self.assertIn(f"{full_cls} .cover-vol-title", css)
                self.assertIn(spec["accent"], css)
                self.assertIn(spec["accent_soft"], css)
                self.assertIn(spec["accent_border"], css)
                seen_accents.add(spec["accent"].upper())
        # All 9 hardcover volumes carry distinct low-saturation accent hues
        self.assertEqual(len(seen_accents), 9)


if __name__ == "__main__":
    unittest.main()
