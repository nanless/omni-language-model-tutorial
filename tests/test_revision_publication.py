"""Regression tests for reader-facing HTML and print publication."""
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from pypdf import PdfReader, PdfWriter
from pypdf.generic import ArrayObject, DictionaryObject, NameObject, NullObject, NumberObject

from scripts import build_site, build_pdf, stage_pages
from scripts.course_home import export_portable as home
from scripts.course_home_en import export_portable as home_en


class SitePublication(unittest.TestCase):
    def test_root_relative_urls_require_the_pages_project_prefix(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "site").mkdir()
            (root / "site/index.html").write_text('<h1 id="lesson">Lesson</h1>')
            page = root / "index.html"
            page.write_text(f'<a href="{stage_pages.PREFIX}site/#lesson">Lesson</a>')
            self.assertEqual(stage_pages.check_links(root), 1)
            for href in ("/site/index.html", "/site/#lesson", "/site/?lang=en"):
                with self.subTest(href=href):
                    page.write_text(f'<a href="{href}">Lesson</a>')
                    with self.assertRaisesRegex(ValueError, "outside Pages project prefix"):
                        stage_pages.check_links(root)

    def test_home_fragment(self):
        for module in (home, home_en):
            template = (module.SOURCE / "index.html").read_text(encoding="utf-8")
            self.assertIn("#course-tracks", template)
            self.assertIn('href="00_overview.html"', template)
            module.validate_fragment_links(template)
            mutated = template.replace('href="00_overview.html"', 'href="00_overview.html#sec-0-6"', 1)
            self.assertNotEqual(mutated, template)
            with self.assertRaisesRegex(ValueError, "sec-0-6"):
                module.validate_fragment_links(mutated)

    def test_bundle_stays_within_upload(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "bundle"
            root.mkdir()
            page = root / "index.html"
            page.write_text('<meta http-equiv="refresh" content="0; url=./a/">'
                            '<a href="https://nanless.github.io/omni-language-model-tutorial/a/?lang=en#yes"></a>'
                            '<a href="https://example.org/ignore"></a>')
            (root / "a").mkdir()
            target = root / "a/index.html"
            target.write_text('<h1 id="yes">Real heading</h1>')
            self.assertEqual(stage_pages.check_links(root), 2)
            target.write_text('<h1 id="no"></h1>')
            with self.assertRaisesRegex(ValueError, "missing anchor"):
                stage_pages.check_links(root)
            target.rename(Path(tmp) / "index.html")
            with self.assertRaisesRegex(ValueError, "missing or outside"):
                stage_pages.check_links(root)

    def test_bundle_requires_all_legacy_redirects_and_exact_destinations(self):
        from scripts.legacy_redirects import active_legacy_html_redirects, load_redirect_spec

        from scripts.legacy_redirects import render_in_page_fragment_redirect_script

        spec = load_redirect_spec()
        active = spec["active_redirects"]
        in_page = spec["in_page_fragment_redirects"]
        self.assertEqual(build_site.LEGACY_HTML_REDIRECTS, active_legacy_html_redirects())
        self.assertEqual(len(build_site.LEGACY_HTML_REDIRECTS), 73)
        target_anchors: dict[str, set[str]] = {}
        for entry in active.values():
            target_anchors.setdefault(entry["default"], set())
            for t_html, t_anchor in entry["parsed_fragments"].values():
                target_anchors.setdefault(t_html, set())
                if t_anchor is not None:
                    target_anchors[t_html].add(t_anchor)
        for src_html, frag_map in in_page.items():
            target_anchors.setdefault(src_html, set())
            for t_html, t_anchor in frag_map.values():
                target_anchors.setdefault(t_html, set())
                target_anchors[t_html].add(t_anchor)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "index.html").write_text("<p>Course</p>", encoding="utf-8")
            for site in ("site", "site_en"):
                (root / site).mkdir()
                for old in active:
                    (root / site / old).write_text(
                        build_site.render_legacy_redirect_html(old, english=(site == "site_en")),
                        encoding="utf-8",
                    )
                for target_html, anchors in target_anchors.items():
                    anchor_tags = "".join(f'<section id="{a}"></section>' for a in sorted(anchors))
                    extra_js = render_in_page_fragment_redirect_script(target_html, in_page) if target_html in in_page else ""
                    (root / site / target_html).write_text(f"<h1>Lesson</h1>{anchor_tags}{extra_js}", encoding="utf-8")
            self.assertGreater(stage_pages.check_bundle(root), 0)
            probe_old = "ex03_neural-codecs-tokenizers.html"
            other_old = "18_multilingual-clinical-bioacoustics.html"
            for site in ("site", "site_en"):
                with self.subTest(site=site):
                    old = root / site / probe_old
                    original = old.read_bytes()
                    old.unlink()
                    with self.assertRaisesRegex(ValueError, f"Missing legacy redirect: {site}/ex03_"):
                        stage_pages.check_bundle(root)
                    # The wrong chapter exists, so simple href checks still succeed.
                    old.write_bytes((root / site / other_old).read_bytes())
                    self.assertGreater(stage_pages.check_links(root), 0)
                    with self.assertRaisesRegex(ValueError, f"Incorrect legacy redirect: {site}/ex03_"):
                        stage_pages.check_bundle(root)
                    old.write_bytes(original)
                    # Removing a mapped DOM anchor on target_html must also fail check_bundle.
                    probe_target = active[probe_old]["default"]
                    saved_target = (root / site / probe_target).read_text(encoding="utf-8")
                    (root / site / probe_target).write_text("<h1>Lesson without anchors</h1>", encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "Missing redirect fragment target anchor"):
                        stage_pages.check_bundle(root)
                    (root / site / probe_target).write_text(saved_target, encoding="utf-8")

    def test_caption_quotes(self):
        for n, alt, expected in [
            (16, '"Mimi\'s A &amp; B"', 'Mimi&#x27;s A &amp; B'),
            (36, "'a \"b\"'", "a &quot;b&quot;"),
            (99, '"Mimi\'s"', "Mimi&#x27;s"),
            (111, '"R1\'s"', "R1&#x27;s"),
            (112, '""', ""),
        ]:
            tag = f'<p><img src="../figures_en/fig{n}_test.png" alt={alt}></p>'
            html, _ = build_site.wrap_and_anchor_figures(tag, english=True)
            self.assertEqual(html.count("<figcaption>"), int(bool(expected)))
            if expected:
                self.assertIn(f"<figcaption>{expected}</figcaption>", html)


class PrintPublication(unittest.TestCase):
    def test_page_targets(self):
        w = PdfWriter()
        a = w.add_blank_page(width=595, height=842)
        b = w.add_blank_page(width=595, height=842)
        ann = DictionaryObject({NameObject("/Subtype"): NameObject("/Link")})
        a[NameObject("/Annots")] = ArrayObject([w._add_object(ann)])

        def validate():
            data = io.BytesIO()
            w.write(data)
            data.seek(0)
            return build_pdf.validate_pdf_links(Path("unused"), reader=PdfReader(data))
        go = DictionaryObject({NameObject("/S"): NameObject("/GoTo")})
        ann[NameObject("/A")] = go
        go[NameObject("/D")] = ArrayObject(
            [b.indirect_reference, NameObject("/XYZ"), NullObject(), NumberObject(100), NullObject()])
        self.assertEqual(validate()["internal_links"], 1)
        go[NameObject("/D")] = NameObject("/missing")
        with self.assertRaisesRegex(SystemExit, "missing"):
            validate()
        del ann["/A"]
        for target in (ArrayObject([NullObject(), NameObject("/Fit")]),
                       ArrayObject([b.indirect_reference, NameObject("/FitR"), NumberObject(3)]),
                       ArrayObject([w._add_object(DictionaryObject()), NameObject("/Fit")])):
            ann[NameObject("/Dest")] = target
            with self.assertRaisesRegex(SystemExit, "p1"):
                validate()

    def test_all_page_sizes(self):
        from types import SimpleNamespace
        def page(width):
            def extract_text(visitor_text):
                visitor_text("Verify full page dimensions", [0.75, 0], [1, 0], None, 15.5)
                return "Verify full page dimensions and margins. End"
            return SimpleNamespace(images=[], mediabox=SimpleNamespace(width=width, height=842),
                                   extract_text=extract_text)
        for which in (1, 2, None):
            reader = SimpleNamespace(pages=[page(150 if n == which else 595) for n in range(3)])
            def validate():
                return build_pdf.validate_pdf_pages(reader, end_marker="End", expected_font_size=15.5,
                                                    lang="en-US")
            if which:
                with self.assertRaisesRegex(SystemExit, f"page {which + 1}"):
                    validate()
            else:
                self.assertEqual(validate()["pages"], 3)

    def test_marked_content_must_match_formula(self):
        from types import SimpleNamespace
        raw = b"/Formula <<\n/MCID 0\n/ActualText (one)\n>> BDC\n0 0 m f\nEMC\n"
        raw += b"/Formula <<\n/MCID 1\n/ActualText (two)\n>> BDC\n0 0 m f\nEMC\n"
        page = SimpleNamespace(get_contents=lambda: SimpleNamespace(get_data=lambda: raw))
        reader = SimpleNamespace(pages=[page])
        build_pdf.verify_formula_text(reader, 0, [(0, "one"), (1, "two")])
        for actual in ("", " ", "two"):
            with self.assertRaisesRegex(ValueError, "page 1 formula"):
                build_pdf.verify_formula_text(reader, 0, [(0, actual), (1, "one")])

    def test_draft_signature(self):
        import json
        from scripts.pdf_input_identity import PDFInputIdentity
        with TemporaryDirectory() as tmp:
            draft, cache = Path(tmp) / "draft.pdf", Path(tmp) / "cache.json"
            draft.write_bytes(b"PDF sample")
            src = PDFInputIdentity("0" * 12, "1" * 64, "2026-12-10")
            cache.write_text(json.dumps(build_pdf.draft_signature(src, draft)))
            self.assertTrue(build_pdf.draft_current(cache, draft, src))
            for changed in [PDFInputIdentity("0" * 12, "1" * 64, "2026-12-11"),
                            PDFInputIdentity("0" * 12, "2" * 64, "2026-12-10"),
                            PDFInputIdentity("3" * 12, "1" * 64, "2026-12-10")]:
                self.assertFalse(build_pdf.draft_current(cache, draft, changed))
            draft.write_bytes(b"PDF")
            self.assertFalse(build_pdf.draft_current(cache, draft, src))
            cache.write_text("{}")
            self.assertFalse(build_pdf.draft_current(cache, draft, src))

    def test_pair_rollback_and_ownership(self):
        import os
        from unittest.mock import patch
        from scripts import build_pdf_both as pair
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            stage = out / "stage"
            stage.mkdir()
            names = ["zh.pdf", "en.pdf"]
            for name in names:
                (out / name).write_text("old")
                (stage / name).write_text("new")
            for name in ["combined-notes.html", "draft-other.pdf"]:
                (out / name).write_text("preserve")
            self.assertEqual(pair.cleanup_dist_temp_files(out), [])
            replace = os.replace
            def fail_second(src, dst):
                if src == stage / names[1]:
                    raise OSError("second")
                replace(src, dst)
            with patch.object(os, "replace", side_effect=fail_second):
                with self.assertRaisesRegex(OSError, "second"):
                    pair.publish_pair(stage, names, out)
            self.assertEqual([(out / n).read_text() for n in names], ["old", "old"])
            (stage / names[0]).write_text("new")
            pair.publish_pair(stage, names, out)
            self.assertEqual([(out / n).read_text() for n in names], ["new", "new"])

    def test_legacy_heading_targets(self):
        from scripts.legacy_redirects import collect_html_anchor_ids, load_redirect_spec
        from scripts.manifest_utils import chapter_by_code_pkg, chapter_section_prefix

        spec = load_redirect_spec()
        dom_cache: dict[tuple[str, str], set[str]] = {}
        for old, entry in spec["active_redirects"].items():
            new = entry["default"]
            self.assertNotIn(new, build_site.LEGACY_HTML_REDIRECTS)
            for directory in ("site", "site_en"):
                for t_html, t_anchor in entry["parsed_fragments"].values():
                    if t_anchor is None:
                        continue
                    key = (directory, t_html)
                    if key not in dom_cache:
                        dom_cache[key] = collect_html_anchor_ids(
                            (build_site.ROOT / directory / t_html).read_text(encoding="utf-8")
                        )
                    self.assertIn(t_anchor, dom_cache[key], f"{directory}/{t_html} missing #{t_anchor} (from {old})")
        data_html = chapter_by_code_pkg("ch09")["file"].replace(".md", ".html")
        self.assertEqual(
            spec["active_redirects"]["10a_data-engineering-and-multimodal-pretraining.html"]["default"],
            data_html,
        )
        m_ex03 = build_site.legacy_fragments("ex03_neural-codecs-tokenizers.html")
        self.assertEqual(m_ex03["e03-01"], "e17-01")
        self.assertEqual(m_ex03["cap-03"], "capstones.html#cap-06")
        self.assertNotIn("e03-999", m_ex03)
        m_ch16 = build_site.legacy_fragments("16_safety-watermarking-privacy.html")
        self.assertEqual(m_ch16["e16-01"], "ex27_audio-llm-safety-guardrails.html#e27-01")
        self.assertNotIn("e16-999", m_ch16)


class ComparisonTests(unittest.TestCase):
    def test_semantic_differences_without_paint_changes(self):
        from scripts.compare_pdf_editions import compare
        from pypdf.generic import TextStringObject
        with TemporaryDirectory() as directory:
            def sample(name, alt, dest, paint=None):
                w = PdfWriter()
                w.add_blank_page(width=595, height=842)
                w.add_blank_page(width=595, height=842)
                if paint:
                    from pypdf.generic import DecodedStreamObject
                    content = DecodedStreamObject()
                    content.set_data(paint)
                    w.pages[0][NameObject("/Contents")] = w._add_object(content)
                w.add_outline_item("Chapter", dest)
                w.root_object[NameObject("/StructTreeRoot")] = DictionaryObject({
                    NameObject("/K"): DictionaryObject({
                        NameObject("/S"): NameObject("/Figure"),
                        NameObject("/Alt"): TextStringObject(alt),
                    })
                })
                path = Path(directory) / name
                w.write(path)
                return path
            original = sample("base.pdf", "description", 0)
            self.assertTrue(compare(original, original)["byte_equal"])
            for changed in (sample("alt.pdf", "", 0), sample("dest.pdf", "description", 1),
                            sample("paint.pdf", "description", 0, b"0 0 10 20 re f")):
                self.assertFalse(compare(original, changed)["checked_semantics_equal"])

    def test_publication_image_contents(self):
        from scripts import publication_inputs as deps
        import hashlib
        with TemporaryDirectory() as temp:
            root = Path(temp)
            for f in ("scripts/publication_inputs.py", "figures/same.png", "figures_en/same.png"):
                (root / f).parent.mkdir(exist_ok=True)
                (root / f).write_bytes(b"first")
            def calc(en):
                assets = deps.publication_assets(root, {"figures": [
                    {"authored": True, "file": "figures/same.png"}]}, english=en)
                return hashlib.sha256(b"".join(p.read_bytes() for p in assets)).digest()
            zh, en = calc(False), calc(True)
            (root / "figures/same.png").write_bytes(b"other")
            self.assertNotEqual(zh, calc(False))
            self.assertEqual(en, calc(True))


class ConcurrentPrintTests(unittest.TestCase):
    def test_interleaved_print_does_not_erase_another_input(self):
        import hashlib
        from concurrent.futures import ThreadPoolExecutor
        from threading import Barrier
        from types import SimpleNamespace
        from unittest.mock import patch
        from scripts.pdf_input_identity import PDFInputIdentity

        both_started = Barrier(2, timeout=20)
        paths = []

        def fake_chrome(html, pdf):
            paths.append(html)
            both_started.wait()
            if html.read_text() == "en":
                raise RuntimeError("interrupted")
            pdf.write_bytes(b"sample")

        def publish(lang):
            digest = "a" * 12
            identity = PDFInputIdentity(digest, hashlib.sha256(lang.encode()).hexdigest(), "2026-12-10")
            args = SimpleNamespace(html_only=False, fast=True, skip_if_unchanged=False, min_pages=1)
            return build_pdf.publish_edition(args, {}, identity, lang, [], lang, lambda: digest)

        with TemporaryDirectory() as tmp, patch("builtins.print"), patch.object(build_pdf, "OUT", Path(tmp)), \
                patch.object(build_pdf, "print_pdf_with_chrome", side_effect=fake_chrome):
            sentinel = Path(tmp) / "combined-notes.html"
            sentinel.write_text("keep")
            with ThreadPoolExecutor(2) as pool:
                zh = pool.submit(publish, "zh")
                en = pool.submit(publish, "en")
                self.assertEqual(zh.result(), 0)
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    en.result()
            self.assertEqual(len(set(paths)), 2)
            self.assertFalse(any(f.exists() for f in paths))
            self.assertEqual((Path(tmp) / "draft-zh.pdf").read_bytes(), b"sample")
            self.assertFalse((Path(tmp) / "draft-en.pdf").exists())
            self.assertEqual(sentinel.read_text(), "keep")

    def test_unsuccessful_child_preserves_previous_pair(self):
        from contextlib import ExitStack
        from unittest.mock import patch
        from scripts import build_pdf_both as pair, build_pdf_en

        def fake_run(_script, args, lang):
            staged = Path(args[args.index("--stage-directory") + 1])
            if lang.startswith("en"):
                return lang, 1, 0, "interrupted"
            (staged / "zh.pdf").write_text("new")
            return lang, 0, 0, ""

        with TemporaryDirectory() as tmp, patch("builtins.print"), ExitStack() as active:
            for name in ("zh.pdf", "en.pdf"):
                (Path(tmp) / name).write_text("original")
            for module, attr, value in [
                (pair, "DIST_DIR", Path(tmp)), (pair, "run", fake_run),
                (build_pdf, "pdf_source_digest", lambda *a, **k: "zh"),
                (build_pdf_en, "pdf_en_source_digest", lambda *a, **k: "en"),
            ]:
                active.enter_context(patch.object(module, attr, value))
            active.enter_context(patch("scripts.manifest_utils.load_manifest", return_value={
                "pdf_filename_zh": "zh.pdf", "pdf_filename_en": "en.pdf"}))
            self.assertEqual(pair.main([]), 1)
            self.assertEqual({f.name: f.read_text() for f in Path(tmp).iterdir()},
                             {"zh.pdf": "original", "en.pdf": "original"})
