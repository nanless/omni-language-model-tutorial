"""Phase 5 PDF Regression Test Suite (ISS-P1-20 + Release Contracts).

Covers:
1. TestPdfTocPageNumbers — End-to-end TOC page-number & dotted-leader
   post-processing, PDF/UA-1 structure/ParentTree integrity, font embedding,
   MathJax vendor asset preservation, and negative mutation-bite assertions.
2. TestPdfNarrowTableNoWrap — HTML short-reference nowrap protection (ZH/EN),
   protected-zone exclusions (pre/code/attrs/LaTeX), CSS/JS nowrap contracts,
   and coordinate-based orphan-wrap detection.
3. TestCompiledReleasePdfContracts — Authoritative release artifact verification
   for both dist/omni-lm-tutorial.pdf (ZH) and dist/omni-lm-tutorial-en.pdf (EN),
   with zero skips.
"""
from __future__ import annotations

import hashlib
import json
import re
import tempfile
import unittest
from pathlib import Path
from typing import Any

from pypdf import PdfReader, PdfWriter
from pypdf.generic import (
    ArrayObject,
    BooleanObject,
    DecodedStreamObject,
    DictionaryObject,
    FloatObject,
    IndirectObject,
    NameObject,
    NumberObject,
    TextStringObject,
)

ROOT = Path(__file__).resolve().parents[1]

from scripts import build_pdf, build_pdf_en, compare_pdf_editions
from scripts.manifest_utils import (
    active_volume_keys,
    authored_chapters,
    edition_cutoff_date,
    is_v3_active,
    load_manifest,
    pdf_delivery_mode,
    volume_pdf_gates,
)
from scripts.pdf_input_identity import html_input_identity
from scripts.pdf_optimize import write_pdf_with_object_streams

MAX_RELEASE_PDF_BYTES = 50 * 1024 * 1024  # 50 MiB = 52,428,800 bytes
# v2.0 three-volume hardcover Vol. 1 (Core Principles & Systems) has 427 symmetric ZH/EN outlines;
# legacy single-volume release has 575. Enforce >= 350 so both editions pass while catching truncated outlines.
MIN_EXPECTED_OUTLINE_TOTAL = 350
A4_WIDTH_PT = 595.28
A4_HEIGHT_PT = 841.89

SAMPLE_MATH_TEXT = "x squared"
SAMPLE_MATH_SHA256 = hashlib.sha256(f"${SAMPLE_MATH_TEXT}$".encode("utf-8")).hexdigest()
SAMPLE_MATH_ALT = f"OMNI-MATH:000001:{SAMPLE_MATH_SHA256}:{SAMPLE_MATH_TEXT}"

# Synthetic TOC layout: (dest_name, label, level, page_index_0based, y_rects)
SYNTHETIC_TOC_ENTRIES: list[tuple[str, str, int, int, list[tuple[float, float, float, float]]]] = [
    ("ch-overview", "00 Overview", 1, 1, [(56.0, 740.0, 320.0, 754.0)]),
    ("ch-ch00", "Ch. 0 Math Foundations", 1, 1, [(56.0, 720.0, 320.0, 734.0)]),
    ("ch-ch00-sec-0-1", "Sec. 0.1 Probability", 2, 1, [(72.0, 702.0, 340.0, 716.0)]),
    ("ch-ch01", "Ch. 1 Pretraining", 1, 2, [(56.0, 724.0, 320.0, 738.0)]),
    # Wrapped 2-line TOC entry sharing /Dest /ch-ch01-sec-1-1 at y=700 and y=686
    (
        "ch-ch01-sec-1-1",
        "Sec. 1.1 Scaling Laws and Compute-Optimal Allocation",
        2,
        2,
        [(72.0, 700.0, 420.0, 712.0), (72.0, 686.0, 290.0, 698.0)],
    ),
    ("ch-ch01-sec-1-1-1", "1.1.1 Chinchilla Frontier", 3, 2, [(88.0, 666.0, 350.0, 680.0)]),
]

SYNTHETIC_OUTLINE: list[dict[str, Any]] = [
    {"id": "ch-overview", "title": "00 Overview", "children": []},
    {
        "id": "ch-ch00",
        "title": "Ch. 0 Math Foundations",
        "children": [{"id": "ch-ch00-sec-0-1", "title": "Sec. 0.1 Probability", "children": []}],
    },
    {
        "id": "ch-ch01",
        "title": "Ch. 1 Pretraining",
        "children": [
            {
                "id": "ch-ch01-sec-1-1",
                "title": "Sec. 1.1 Scaling Laws and Compute-Optimal Allocation",
                "children": [{"id": "ch-ch01-sec-1-1-1", "title": "1.1.1 Chinchilla Frontier"}],
            }
        ],
    },
]

# Destination 1-based page numbers (cover=1, TOC=2..3, chapters=4..9, colophon=10)
SYNTHETIC_DEST_PAGES: dict[str, int] = {
    "ch-overview": 4,
    "ch-ch00": 5,
    "ch-ch00-sec-0-1": 6,
    "ch-ch01": 7,
    "ch-ch01-sec-1-1": 8,
    "ch-ch01-sec-1-1-1": 9,
}


def _make_base_font() -> DictionaryObject:
    return DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
            NameObject("/Encoding"): NameObject("/WinAnsiEncoding"),
        }
    )


def _pdf_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _make_content_stream(commands: str) -> DecodedStreamObject:
    stream = DecodedStreamObject()
    stream.set_data(commands.encode("latin-1", errors="replace"))
    return stream


def _make_link_annotation(
    rect: tuple[float, float, float, float],
    dest_name: str,
    struct_parent: int,
) -> DictionaryObject:
    return DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Annot"),
            NameObject("/Subtype"): NameObject("/Link"),
            NameObject("/Rect"): ArrayObject([FloatObject(v) for v in rect]),
            NameObject("/Border"): ArrayObject([NumberObject(0), NumberObject(0), NumberObject(0)]),
            NameObject("/Dest"): NameObject(f"/{dest_name}"),
            NameObject("/StructParent"): NumberObject(struct_parent),
        }
    )


def build_synthetic_tagged_raw_pdf(output_path: Path, *, end_banner: str) -> Path:
    """Build a 10-page A4 tagged raw PDF simulating Chrome --export-tagged-pdf."""
    writer = PdfWriter()
    font_ref = writer._add_object(_make_base_font())
    resources = DictionaryObject(
        {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref})}
    )

    page_refs: list[IndirectObject] = []
    for _page_idx in range(10):
        page = writer.add_blank_page(width=A4_WIDTH_PT, height=A4_HEIGHT_PT)
        page[NameObject("/Resources")] = resources
        page_refs.append(page.indirect_reference)

    # Page 1: Cover page
    cover_stream = _make_content_stream(
        "BT /F1 24 Tf 72 700 Td (OMNI-LM Monograph) Tj ET\n"
        "BT /F1 12 Tf 72 670 Td (Phase 5 Regression Test Fixture) Tj ET\n"
    )
    writer.pages[0][NameObject("/Contents")] = writer._add_object(cover_stream)

    # Pages 2 & 3: 2-page TOC with /Link annotations and /StructTreeRoot links
    page_toc_streams: dict[int, list[str]] = {
        1: ["BT /F1 16 Tf 56 780 Td (Table of Contents) Tj ET"],
        2: ["BT /F1 16 Tf 56 780 Td (Table of Contents - Continued) Tj ET"],
    }
    page_annots: dict[int, ArrayObject] = {1: ArrayObject(), 2: ArrayObject()}
    parent_tree_nums = ArrayObject()
    struct_parent_idx = 0

    doc_elem = DictionaryObject(
        {NameObject("/Type"): NameObject("/StructElem"), NameObject("/S"): NameObject("/Document")}
    )
    doc_ref = writer._add_object(doc_elem)
    sect_elem = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/StructElem"),
            NameObject("/S"): NameObject("/Sect"),
            NameObject("/P"): doc_ref,
        }
    )
    sect_ref = writer._add_object(sect_elem)
    list_elem = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/StructElem"),
            NameObject("/S"): NameObject("/L"),
            NameObject("/P"): sect_ref,
        }
    )
    list_ref = writer._add_object(list_elem)
    list_kids = ArrayObject()

    for dest_name, label, _level, p_idx, rects in SYNTHETIC_TOC_ENTRIES:
        if len(rects) == 2:
            line1, line2 = "Sec. 1.1 Scaling Laws and", "Compute-Optimal Allocation"
            page_toc_streams[p_idx].append(
                f"BT /F1 10.5 Tf {rects[0][0]:.2f} {rects[0][1] + 2:.2f} Td ({_pdf_escape(line1)}) Tj ET"
            )
            page_toc_streams[p_idx].append(
                f"BT /F1 10.5 Tf {rects[1][0]:.2f} {rects[1][1] + 2:.2f} Td ({_pdf_escape(line2)}) Tj ET"
            )
        else:
            x0, y0, _, _ = rects[0]
            page_toc_streams[p_idx].append(
                f"BT /F1 10.5 Tf {x0:.2f} {y0 + 2:.2f} Td ({_pdf_escape(label)}) Tj ET"
            )

        li_elem = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/StructElem"),
                NameObject("/S"): NameObject("/LI"),
                NameObject("/P"): list_ref,
            }
        )
        li_ref = writer._add_object(li_elem)
        lbody_elem = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/StructElem"),
                NameObject("/S"): NameObject("/LBody"),
                NameObject("/P"): li_ref,
            }
        )
        lbody_ref = writer._add_object(lbody_elem)
        lbody_kids = ArrayObject()

        for rect in rects:
            link_struct = DictionaryObject(
                {
                    NameObject("/Type"): NameObject("/StructElem"),
                    NameObject("/S"): NameObject("/Link"),
                    NameObject("/P"): lbody_ref,
                }
            )
            link_struct_ref = writer._add_object(link_struct)
            annot_obj = _make_link_annotation(rect, dest_name, struct_parent_idx)
            annot_ref = writer._add_object(annot_obj)
            page_annots[p_idx].append(annot_ref)

            objr = DictionaryObject(
                {
                    NameObject("/Type"): NameObject("/OBJR"),
                    NameObject("/Obj"): annot_ref,
                    NameObject("/Pg"): page_refs[p_idx],
                }
            )
            link_struct[NameObject("/K")] = ArrayObject([objr])
            lbody_kids.append(link_struct_ref)
            parent_tree_nums.extend([NumberObject(struct_parent_idx), link_struct_ref])
            struct_parent_idx += 1

        lbody_elem[NameObject("/K")] = lbody_kids
        li_elem[NameObject("/K")] = ArrayObject([lbody_ref])
        list_kids.append(li_ref)

    for p_idx in (1, 2):
        writer.pages[p_idx][NameObject("/Contents")] = writer._add_object(
            _make_content_stream("\n".join(page_toc_streams[p_idx]) + "\n")
        )
        writer.pages[p_idx][NameObject("/Annots")] = page_annots[p_idx]
        writer.pages[p_idx][NameObject("/Tabs")] = NameObject("/S")

    # Pages 4..9: Chapter destination pages with 0.75 CTM body text (15.5px EN body)
    sect_kids = ArrayObject([list_ref])
    for dest_name, page_1based in SYNTHETIC_DEST_PAGES.items():
        p_idx = page_1based - 1
        writer.add_named_destination(dest_name, p_idx)
        cmds = [
            "q 0.75 0 0 0.75 0 0 cm",
            f"BT /F1 20 Tf 75 1000 Td ({_pdf_escape(dest_name)}) Tj ET",
            "BT /F1 15.5 Tf 75 960 Td (Body paragraph rendered at 15.5px under 0.75 CTM for regression verification.) Tj ET",
            "BT /F1 15.5 Tf 75 935 Td (Secondary prose line rendered at 15.5px under 0.75 CTM with deterministic layout.) Tj ET",
            "Q",
        ]
        if page_1based == 6:
            p_math_idx = struct_parent_idx
            struct_parent_idx += 1
            writer.pages[p_idx][NameObject("/StructParents")] = NumberObject(p_math_idx)
            cmds.append("/Figure <</MCID 0>> BDC BT /F1 12 Tf 72 600 Td (x2) Tj ET EMC")
            fig_elem = DictionaryObject(
                {
                    NameObject("/Type"): NameObject("/StructElem"),
                    NameObject("/S"): NameObject("/Figure"),
                    NameObject("/P"): sect_ref,
                    NameObject("/Alt"): TextStringObject(SAMPLE_MATH_ALT),
                    NameObject("/Pg"): page_refs[p_idx],
                    NameObject("/K"): NumberObject(0),
                }
            )
            fig_ref = writer._add_object(fig_elem)
            sect_kids.append(fig_ref)
            parent_tree_nums.extend([NumberObject(p_math_idx), ArrayObject([fig_ref])])
        writer.pages[p_idx][NameObject("/Contents")] = writer._add_object(
            _make_content_stream("\n".join(cmds) + "\n")
        )

    # Page 10: Closing colophon containing exact ASCII monograph end banner
    colophon_stream = _make_content_stream(
        "q 0.75 0 0 0.75 0 0 cm\n"
        f"BT /F1 15.5 Tf 75 900 Td ({_pdf_escape(end_banner)}) Tj ET\n"
        "BT /F1 15.5 Tf 75 860 Td (All chapters complete and verified for Phase 5 PDF/UA-1 regression suite.) Tj ET\n"
        "Q\n"
    )
    writer.pages[9][NameObject("/Contents")] = writer._add_object(colophon_stream)

    # Add non-standard role (/NonStruct) so /RoleMap is guaranteed non-empty
    nonstruct_elem = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/StructElem"),
            NameObject("/S"): NameObject("/NonStruct"),
            NameObject("/P"): sect_ref,
        }
    )
    sect_kids.append(writer._add_object(nonstruct_elem))

    list_elem[NameObject("/K")] = list_kids
    sect_elem[NameObject("/K")] = sect_kids
    doc_elem[NameObject("/K")] = ArrayObject([sect_ref])

    parent_tree = DictionaryObject({NameObject("/Nums"): parent_tree_nums})
    struct_root = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/StructTreeRoot"),
            NameObject("/K"): ArrayObject([doc_ref]),
            NameObject("/ParentTree"): writer._add_object(parent_tree),
            NameObject("/ParentTreeNextKey"): NumberObject(struct_parent_idx),
        }
    )
    struct_root_ref = writer._add_object(struct_root)
    doc_elem[NameObject("/P")] = struct_root_ref

    writer._root_object[NameObject("/StructTreeRoot")] = struct_root_ref
    writer._root_object[NameObject("/MarkInfo")] = DictionaryObject(
        {NameObject("/Marked"): BooleanObject(True)}
    )
    writer._root_object[NameObject("/Lang")] = TextStringObject("en")
    writer._root_object[NameObject("/ViewerPreferences")] = DictionaryObject(
        {NameObject("/DisplayDocTitle"): BooleanObject(True)}
    )

    with output_path.open("wb") as fh:
        writer.write(fh)
    return output_path


def _extract_positioned_spans(page: Any) -> list[tuple[float, float, str]]:
    """Extract user-space (x, y, text) spans from a pypdf Page using visitor_text."""
    spans: list[tuple[float, float, str]] = []

    def visitor(text: str, cm: Any, tm: Any, _font_dict: Any, _font_size: Any) -> None:
        cleaned = (text or "").strip()
        if cleaned and tm is not None and len(tm) >= 6:
            if cm is not None and len(cm) >= 6:
                x = float(tm[4]) * float(cm[0]) + float(tm[5]) * float(cm[2]) + float(cm[4])
                y = float(tm[4]) * float(cm[1]) + float(tm[5]) * float(cm[3]) + float(cm[5])
            else:
                x, y = float(tm[4]), float(tm[5])
            spans.append((x, y, cleaned))

    page.extract_text(visitor_text=visitor)
    return spans


def _sha256_tree(directory: Path) -> dict[str, str]:
    digests: dict[str, str] = {}
    if not directory.exists():
        return digests
    for path in sorted(p for p in directory.rglob("*") if p.is_file()):
        digests[path.relative_to(directory).as_posix()] = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
    return digests


class TestPdfTocPageNumbers(unittest.TestCase):
    """End-to-end TOC page-number & dotted-leader post-processing tests."""

    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.tmp = Path(self.tmpdir.name)
        self.manifest = dict(load_manifest())
        self.end_banner = "End of Monograph - All 25 Chapters Complete"
        self.manifest["monograph_end_banner_en"] = self.end_banner
        self.raw_pdf = build_synthetic_tagged_raw_pdf(
            self.tmp / "raw.pdf", end_banner=self.end_banner
        )
        self.out_pdf = self.tmp / "final.pdf"
        raw_html = (
            '<!doctype html><html lang="en"><head>'
            '<meta name="tutorial-source-digest" content="000000000000">'
            '<meta name="tutorial-build-date" content="2026-12-20">'
            "</head><body>"
            f"${SAMPLE_MATH_TEXT}$"
            "</body></html>"
        )
        self.html_text = build_pdf.label_pdf_math_sources(raw_html)
        self.identity = html_input_identity(self.html_text.encode("utf-8"))
        self.mathjax_dir = ROOT / "scripts" / "vendor" / "mathjax-3.2.2"
        self.mathjax_before = _sha256_tree(self.mathjax_dir)

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def _run_postprocess(self) -> PdfReader:
        build_pdf.postprocess_and_validate_pdf(
            self.raw_pdf,
            self.out_pdf,
            html_text=self.html_text,
            outline=SYNTHETIC_OUTLINE,
            identity=self.identity,
            manifest=self.manifest,
            lang="en",
            expected_font_size=15.5,
            min_pages=10,
        )
        return PdfReader(str(self.out_pdf))

    def test_toc_page_numbers_exact_and_right_aligned(self) -> None:
        reader = self._run_postprocess()
        found: dict[str, tuple[float, float, str]] = {}

        for p_idx in (1, 2):
            spans = _extract_positioned_spans(reader.pages[p_idx])
            right_nums = [(x, y, t) for (x, y, t) in spans if x >= 490.0 and t.isdigit()]
            page_entries = [e for e in SYNTHETIC_TOC_ENTRIES if e[3] == p_idx]
            for dest_name, _label, _lvl, _pi, rects in page_entries:
                target_y = min(r[1] for r in rects)
                matches = [rn for rn in right_nums if abs(rn[1] - target_y) <= 8.0]
                self.assertEqual(
                    len(matches),
                    1,
                    f"Expected exactly 1 right-aligned page number for {dest_name} near y={target_y}, got {matches}",
                )
                found[dest_name] = matches[0]
                self.assertEqual(
                    int(matches[0][2]),
                    SYNTHETIC_DEST_PAGES[dest_name],
                    f"Page number mismatch for {dest_name}",
                )

        self.assertEqual(len(found), len(SYNTHETIC_TOC_ENTRIES))

    def test_wrapped_toc_item_single_stamp_and_clickable_rect(self) -> None:
        reader = self._run_postprocess()
        page3 = reader.pages[2]
        spans = _extract_positioned_spans(page3)
        upper_nums = [(x, y, t) for (x, y, t) in spans if x >= 490.0 and t.isdigit() and abs(y - 700.0) <= 6.0]
        lower_nums = [(x, y, t) for (x, y, t) in spans if x >= 490.0 and t.isdigit() and abs(y - 686.0) <= 6.0]
        self.assertEqual(len(upper_nums), 0, "Wrapped TOC item must NOT stamp a page number on line 1")
        self.assertEqual(len(lower_nums), 1, "Wrapped TOC item must stamp exactly once on line 2")
        self.assertEqual(int(lower_nums[0][2]), SYNTHETIC_DEST_PAGES["ch-ch01-sec-1-1"])

        annots = [a.get_object() for a in page3.get("/Annots", [])]
        wrapped_annots = [
            a for a in annots if str(a.get("/Dest", "")).lstrip("/") == "ch-ch01-sec-1-1"
        ]
        self.assertGreaterEqual(len(wrapped_annots), 2)
        max_x2 = max(float(a["/Rect"][2]) for a in wrapped_annots)
        self.assertGreaterEqual(
            max_x2,
            550.0,
            f"Wrapped TOC /Link /Rect right edge must extend >= 550 pt (got {max_x2})",
        )

    def test_dotted_leader_wrapped_in_layout_artifact(self) -> None:
        reader = self._run_postprocess()
        for p_idx in (1, 2):
            page = reader.pages[p_idx]
            text = page.extract_text() or ""
            self.assertNotIn("....", text, f"Dotted leader polluted extract_text() on page {p_idx + 1}")
            contents = page.get_contents()
            raw_bytes = contents.get_data() if contents is not None else b""
            raw_stream = raw_bytes.decode("latin-1", errors="replace")
            self.assertIn("/Artifact", raw_stream)
            self.assertIn("/Layout", raw_stream)
            self.assertIn("BDC", raw_stream)
            self.assertIn("EMC", raw_stream)

    def test_embedded_toc_font_pdfua_compliant_and_mathjax_untouched(self) -> None:
        reader = self._run_postprocess()
        toc_fonts = reader.pages[1]["/Resources"]["/Font"].get_object()
        embedded_truetype_found = False
        for _fname, fobj_ref in toc_fonts.items():
            fobj = fobj_ref.get_object()
            if str(fobj.get("/Subtype")) == "/TrueType":
                self.assertIn("/FontDescriptor", fobj, "TrueType font missing /FontDescriptor")
                fd = fobj["/FontDescriptor"].get_object()
                self.assertIn("/FontFile2", fd, "TrueType /FontDescriptor missing /FontFile2")
                self.assertIn("/ToUnicode", fobj, "TrueType font missing /ToUnicode CMap")
                embedded_truetype_found = True
        self.assertTrue(
            embedded_truetype_found,
            "Expected embedded /TrueType TOC font with /FontFile2 and /ToUnicode",
        )
        self.assertEqual(
            self.mathjax_before,
            _sha256_tree(self.mathjax_dir),
            "scripts/vendor/mathjax-3.2.2/ files must remain byte-for-byte untouched",
        )

    def test_compare_pdf_editions_records_clean(self) -> None:
        reader = self._run_postprocess()
        recs = list(compare_pdf_editions.records(reader))
        self.assertGreater(len(recs), 0)
        unresolved = [
            (k, v) for k, v in recs if isinstance(v, dict) and v.get("/P") == "unresolved parent"
        ]
        self.assertEqual(unresolved, [], f"Unresolved /StructElem parents: {unresolved}")

        # RT01-P1-A & RT01-P1-B: verify /LI -> /LBody span parent resolution and /Kids-only /ParentTree
        w_kids = PdfWriter()
        p0 = w_kids.add_blank_page(width=A4_WIDTH_PT, height=A4_HEIGHT_PT)
        doc_r = w_kids._add_object(
            DictionaryObject({NameObject("/Type"): NameObject("/StructElem"), NameObject("/S"): NameObject("/Document")})
        )
        li_obj = DictionaryObject(
            {NameObject("/Type"): NameObject("/StructElem"), NameObject("/S"): NameObject("/LI"), NameObject("/P"): doc_r}
        )
        li_r = w_kids._add_object(li_obj)
        lbody_r = w_kids._add_object(
            DictionaryObject({NameObject("/Type"): NameObject("/StructElem"), NameObject("/S"): NameObject("/LBody"), NameObject("/P"): li_r})
        )
        li_obj[NameObject("/K")] = ArrayObject([lbody_r])
        resolved_parent = build_pdf._resolve_toc_span_parent(w_kids, li_r, doc_r)
        self.assertEqual(resolved_parent, lbody_r, "/LI StructParent must resolve to its /LBody child")

        kid_leaf = w_kids._add_object(
            DictionaryObject(
                {
                    NameObject("/Nums"): ArrayObject([NumberObject(0), li_r]),
                    NameObject("/Limits"): ArrayObject([NumberObject(0), NumberObject(0)]),
                }
            )
        )
        pt_kids_only = DictionaryObject({NameObject("/Kids"): ArrayObject([kid_leaf])})
        sr_obj = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/StructTreeRoot"),
                NameObject("/ParentTree"): w_kids._add_object(pt_kids_only),
                NameObject("/ParentTreeNextKey"): NumberObject(1),
            }
        )
        alloc_arr = build_pdf._ensure_page_parent_array(w_kids, p0, sr_obj, pt_kids_only)
        self.assertIsInstance(alloc_arr, ArrayObject)
        self.assertEqual(int(p0["/StructParents"]), 1)

    def test_mutation_off_by_one_toc_page_number_fails_validation(self) -> None:
        self._run_postprocess()
        mutated_path = self.tmp / "mutated_off_by_one.pdf"
        reader = PdfReader(str(self.out_pdf))
        writer = PdfWriter(clone_from=reader)

        page2 = writer.pages[1]
        raw = page2.get_contents().get_data().decode("latin-1", errors="replace")
        mutated_raw, count = re.subn(r"\(4\)\s*Tj", "(5) Tj", raw, count=1)
        self.assertEqual(count, 1, "Failed to locate stamped '(4) Tj' in TOC page 2 stream")
        page2[NameObject("/Contents")] = writer._add_object(_make_content_stream(mutated_raw))
        with mutated_path.open("wb") as fh:
            write_pdf_with_object_streams(writer, fh)

        with self.assertRaises((AssertionError, ValueError, RuntimeError)):
            build_pdf.validate_pdf_toc_page_numbers(mutated_path, SYNTHETIC_OUTLINE)

    def test_mutation_removed_toc_page_numbers_fails_validation(self) -> None:
        self._run_postprocess()
        mutated_path = self.tmp / "mutated_stripped.pdf"
        reader = PdfReader(str(self.out_pdf))
        writer = PdfWriter(clone_from=reader)

        page2 = writer.pages[1]
        raw = page2.get_contents().get_data().decode("latin-1", errors="replace")
        stripped_raw, count = re.subn(r"\(\d+\)\s*Tj", "() Tj", raw)
        self.assertGreater(count, 0, "Failed to locate any stamped numeric Tj on TOC page 2")
        page2[NameObject("/Contents")] = writer._add_object(_make_content_stream(stripped_raw))
        with mutated_path.open("wb") as fh:
            write_pdf_with_object_streams(writer, fh)

        with self.assertRaises((AssertionError, ValueError, RuntimeError)):
            build_pdf.validate_pdf_toc_page_numbers(mutated_path, SYNTHETIC_OUTLINE)


class TestPdfNarrowTableNoWrap(unittest.TestCase):
    """Short-reference nowrap HTML protection, CSS/JS contracts & orphan-wrap checks."""

    def test_zh_short_references_wrapped_in_nowrap_span(self) -> None:
        samples = [
            "第 0 章",
            "第 13 章",
            "第 13～14 章",
            "第 19 章",
            "第 7 层",
            "第 6 阶段",
            "阶段 1～3",
            "附录 A–C",
            "表 11-1a",
            "式 (8)",
            "关卡 1A + 2b",
            "ch13 清单",
        ]
        html = (
            "<table><tbody>"
            '<tr><td><a href="#ch-ch13">第 13 章</a></td>'
            + "".join(f"<td>{s}</td>" for s in samples)
            + "</tr></tbody></table>"
        )
        out = build_pdf.protect_pdf_short_references(html, english=False)
        for s in samples:
            self.assertIn(
                f'<span class="tutorial-nowrap-ref">{s}</span>',
                out,
                f"Expected ZH reference {s!r} to be wrapped in tutorial-nowrap-ref",
            )
        self.assertIn('<a href="#ch-ch13"><span class="tutorial-nowrap-ref">第 13 章</span></a>', out)
        # Idempotence check
        self.assertEqual(out, build_pdf.protect_pdf_short_references(out, english=False))

    def test_protected_zones_and_latex_untouched_and_math_compatible(self) -> None:
        html = (
            "<pre><code>第 13 章</code></pre>"
            "<code>Ch. 13</code>"
            '<!-- 式 <a class="eq-ref" href="#e">(1-1)</a> -->'
            '<p title="第 13 章" alt="Chapter 13">正文 第 13 章</p>'
            '<p>Inline $x_{\\text{第 1 章}}$ and display $$\\text{Chapter 10} \\tag{10-1}$$</p>'
        )
        out = build_pdf.protect_pdf_short_references(html, english=False)
        self.assertIn("<pre><code>第 13 章</code></pre>", out)
        self.assertIn("<code>Ch. 13</code>", out)
        self.assertIn('<!-- 式 <a class="eq-ref" href="#e">(1-1)</a> -->', out)
        self.assertIn('title="第 13 章" alt="Chapter 13"', out)
        self.assertIn("$x_{\\text{第 1 章}}$", out)
        self.assertIn("$$\\text{Chapter 10} \\tag{10-1}$$", out)
        self.assertIn('正文 <span class="tutorial-nowrap-ref">第 13 章</span>', out)

        labeled = build_pdf.label_pdf_math_sources(f"<html><head></head><body>{out}</body></html>")
        self.assertIsInstance(labeled, str)
        self.assertNotIn('title="<span', labeled)

    def test_en_short_references_wrapped_in_nowrap_span(self) -> None:
        samples = [
            "Ch. 0",
            "Ch. 13",
            "Ch. 11–12",
            "Chapters 11–12",
            "Chapter 10",
            "Sec. 3.2",
            "Fig. 143",
            "Table 3-2",
            "Equation (8)",
            "Eq. (3-14)",
            "Eq. (4-27a)",
            "App. C",
            "Appendices A–C",
            "Track B",
            "Stages 4–5",
            "Part III",
            "Gate 1A + 2b",
            "Lab 4",
            "ch13 Manifest",
        ]
        html = "<table><tr>" + "".join(f"<td>{s}</td>" for s in samples) + "</tr></table><p>Tested in Lab 4.</p>"
        out = build_pdf.protect_pdf_short_references(html, english=True)
        for s in samples:
            self.assertIn(
                f'<span class="tutorial-nowrap-ref">{s}</span>',
                out,
                f"Expected EN reference {s!r} to be wrapped in tutorial-nowrap-ref",
            )
        self.assertIn('Tested in <span class="tutorial-nowrap-ref">Lab 4</span>.', out)
        # False-positive exclusions: latency prose ("Gate 160") & numbered heading ("Lab 2. First")
        prose = "<p>Turn-Taking Gate 160-250 ms and Zero-GPU Lab 2. First Run</p>"
        prose_out = build_pdf.protect_pdf_short_references(prose, english=True)
        self.assertNotIn("tutorial-nowrap-ref", prose_out)
        # Prefixed eq-ref / fig-ref anchors must bind prefix + anchor together idempotently
        linked = (
            '<p>See Eqs. <a class="eq-ref" href="#ch-ch02-eq-2-12">(2-12)</a> '
            'and Figure <a class="fig-ref" href="#ch-ch01-fig-97">97</a>.</p>'
        )
        linked_out = build_pdf.protect_pdf_short_references(linked, english=True)
        self.assertIn(
            '<span class="tutorial-nowrap-ref">Eqs. <a class="eq-ref" href="#ch-ch02-eq-2-12">(2-12)</a></span>',
            linked_out,
        )
        self.assertIn(
            '<span class="tutorial-nowrap-ref">Figure <a class="fig-ref" href="#ch-ch01-fig-97">97</a></span>',
            linked_out,
        )
        self.assertEqual(linked_out, build_pdf.protect_pdf_short_references(linked_out, english=True))

    def test_pdf_css_and_js_preserve_nowrap_contract(self) -> None:
        css = build_pdf.PDF_CSS
        self.assertIn(".tutorial-nowrap-ref", css)
        self.assertIn("a.fig-ref", css)
        self.assertRegex(css, r"\.tutorial-nowrap-ref[^{]*\{[^}]*white-space\s*:\s*nowrap")
        self.assertRegex(css, r"a\.fig-ref[^{]*\{[^}]*white-space\s*:\s*nowrap")

        js_src = (ROOT / "scripts" / "pdf_math.js").read_text(encoding="utf-8")
        self.assertIn("tutorial-nowrap-ref", js_src)
        self.assertIn("minNowrapWidths", js_src)

    def test_find_pdf_orphan_reference_wraps_coordinate_precision(self) -> None:
        clean_lines = [
            (60.0, 500.0, "第 13 章"),
            (180.0, 500.0, "Ch. 13"),
            (60.0, 460.0, "Turn-Taking Gate"),
            (60.0, 446.0, "160–250 ms"),
            (60.0, 410.0, "Zero-GPU Textbook & Lab"),
            (60.0, 396.0, "2. Your First Experiment"),
        ]
        self.assertEqual(build_pdf.find_pdf_orphan_reference_wraps(clean_lines), [])

        adj_col_lines = [
            (60.0, 500.0, "第 13"),
            (220.0, 488.0, "章"),
            (300.0, 500.0, "Ch."),
            (460.0, 488.0, "13"),
        ]
        self.assertEqual(build_pdf.find_pdf_orphan_reference_wraps(adj_col_lines), [])

        for wrapped_zh in (
            [(60.0, 500.0, "第 13"), (60.0, 488.0, "章")],
            [(60.0, 500.0, "表"), (60.0, 488.0, "3-2")],
            [(60.0, 500.0, "阶段"), (60.0, 488.0, "1～3")],
        ):
            self.assertTrue(build_pdf.find_pdf_orphan_reference_wraps(wrapped_zh, english=False))

        for wrapped_en in (
            [(180.0, 500.0, "Ch."), (180.0, 488.0, "13")],
            [(180.0, 500.0, "Table"), (180.0, 488.0, "3-2")],
            [(180.0, 500.0, "Appendices A–"), (180.0, 488.0, "C")],
        ):
            self.assertTrue(build_pdf.find_pdf_orphan_reference_wraps(wrapped_en, english=True))

    def test_anchor_range_and_multinum_references_wrapped(self) -> None:
        zh_html = (
            "<table><tr>"
            '<td><a class="fig-ref" href="#ch-ch18-fig-136">图 136</a>～'
            '<a class="fig-ref" href="#ch-ch18-fig-137">137</a></td>'
            '<td>图 <a class="fig-ref" href="#ch-ch00-fig-1">1</a>～'
            '<a class="fig-ref" href="#ch-ch00-fig-4">4</a></td>'
            "<td>第 1、12 章 与 第 9～10、13 章</td>"
            "<td>配图 16 张；每一大格代表 10 倍差距；上表 24 kHz</td>"
            "</tr></table>"
        )
        zh_out = build_pdf.protect_pdf_short_references(zh_html, english=False)
        self.assertIn(
            '<span class="tutorial-nowrap-ref"><a class="fig-ref" href="#ch-ch18-fig-136">图 136</a>'
            '～<a class="fig-ref" href="#ch-ch18-fig-137">137</a></span>',
            zh_out,
        )
        self.assertIn(
            '<span class="tutorial-nowrap-ref">图 <a class="fig-ref" href="#ch-ch00-fig-1">1</a>'
            '～<a class="fig-ref" href="#ch-ch00-fig-4">4</a></span>',
            zh_out,
        )
        self.assertIn('<span class="tutorial-nowrap-ref">第 1、12 章</span>', zh_out)
        self.assertIn('<span class="tutorial-nowrap-ref">第 9～10、13 章</span>', zh_out)
        self.assertIn("<td>配图 16 张；每一大格代表 10 倍差距；上表 24 kHz</td>", zh_out)
        self.assertEqual(zh_out, build_pdf.protect_pdf_short_references(zh_out, english=False))

        en_html = (
            "<p>"
            'Figs. <a class="fig-ref" href="#ch-ch00-fig-1">1</a>–'
            '<a class="fig-ref" href="#ch-ch00-fig-4">4</a>, '
            'Eqs. <a class="eq-ref" href="#e1">(2-12)</a>–<a class="eq-ref" href="#e2">(2-13)</a>, '
            "Ch 1, App A, and 4-Ch 1st-Order Ambisonics."
            "</p>"
        )
        en_out = build_pdf.protect_pdf_short_references(en_html, english=True)
        self.assertIn(
            '<span class="tutorial-nowrap-ref">Figs. <a class="fig-ref" href="#ch-ch00-fig-1">1</a>'
            '–<a class="fig-ref" href="#ch-ch00-fig-4">4</a></span>',
            en_out,
        )
        self.assertIn(
            '<span class="tutorial-nowrap-ref">Eqs. <a class="eq-ref" href="#e1">(2-12)</a>'
            '–<a class="eq-ref" href="#e2">(2-13)</a></span>',
            en_out,
        )
        self.assertIn('<span class="tutorial-nowrap-ref">Ch 1</span>', en_out)
        self.assertIn('<span class="tutorial-nowrap-ref">App A</span>', en_out)
        self.assertIn("4-Ch 1st-Order", en_out)
        self.assertEqual(en_out, build_pdf.protect_pdf_short_references(en_out, english=True))

    @staticmethod
    def _build_tagged_unicode_fixture_pdf(
        blocks: list[tuple[str, list[tuple[float, float, str, str | None]]]],
    ) -> PdfReader:
        """Build an in-memory PDF/UA-1 tagged PDF with Type0 Identity-H Unicode text & /Link /Annots."""
        import io

        all_chars = "".join(txt for _role, lines in blocks for (_x, _y, txt, _dest) in lines) + " "
        uniq = sorted(set(all_chars))
        ch_to_cid = {ch: idx + 1 for idx, ch in enumerate(uniq)}
        bf_lines = [f"<{cid:04X}> <{ord(ch):04X}>" for ch, cid in ch_to_cid.items()]
        cmap = (
            "/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n"
            "/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n"
            "/CMapName /Adobe-Identity-UCS def\n/CMapType 2 def\n"
            "1 begincodespacerange\n<0000> <FFFF>\nendcodespacerange\n"
            f"{len(bf_lines)} beginbfchar\n" + "\n".join(bf_lines) + "\nendbfchar\n"
            "endcmap\nCMapName currentdict /CMap defineresource pop\nend\nend\n"
        )

        writer = PdfWriter()
        cmap_stream = DecodedStreamObject()
        cmap_stream.set_data(cmap.encode("ascii"))
        cid_font = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/CIDFontType2"),
                NameObject("/BaseFont"): NameObject("/FixtureUnicodeCID"),
                NameObject("/DW"): NumberObject(1000),
            }
        )
        type0 = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type0"),
                NameObject("/BaseFont"): NameObject("/FixtureUnicode"),
                NameObject("/Encoding"): NameObject("/Identity-H"),
                NameObject("/DescendantFonts"): ArrayObject([writer._add_object(cid_font)]),
                NameObject("/ToUnicode"): writer._add_object(cmap_stream),
            }
        )
        font_ref = writer._add_object(type0)

        page = writer.add_blank_page(width=A4_WIDTH_PT, height=A4_HEIGHT_PT)
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/FU"): font_ref})}
        )
        page[NameObject("/StructParents")] = NumberObject(0)

        doc_elem = DictionaryObject(
            {NameObject("/Type"): NameObject("/StructElem"), NameObject("/S"): NameObject("/Document")}
        )
        doc_ref = writer._add_object(doc_elem)
        doc_kids = ArrayObject()
        mcid_parent_refs = ArrayObject()
        annots = ArrayObject()
        stream_cmds: list[str] = []
        mcid = 0

        for role, spans in blocks:
            blk_elem = DictionaryObject(
                {
                    NameObject("/Type"): NameObject("/StructElem"),
                    NameObject("/S"): NameObject(role),
                    NameObject("/P"): doc_ref,
                }
            )
            blk_ref = writer._add_object(blk_elem)
            blk_kids = ArrayObject()
            for x, y, txt, dest_name in spans:
                hex_str = "<" + "".join(f"{ch_to_cid[c]:04X}" for c in txt) + ">"
                stream_cmds.append(
                    f"{role} <</MCID {mcid}>> BDC BT /FU 10.5 Tf {x:.2f} {y:.2f} Td {hex_str} Tj ET EMC"
                )
                blk_kids.append(NumberObject(mcid))
                mcid_parent_refs.append(blk_ref)
                if dest_name:
                    est_w = max(18.0, build_pdf._estimate_span_width(txt, 10.5))
                    annots.append(
                        writer._add_object(
                            _make_link_annotation((x, y - 2.0, x + est_w, y + 10.0), dest_name, mcid + 100)
                        )
                    )
                mcid += 1
            blk_elem[NameObject("/K")] = blk_kids
            doc_kids.append(blk_ref)

        doc_elem[NameObject("/K")] = doc_kids
        parent_tree = DictionaryObject(
            {NameObject("/Nums"): ArrayObject([NumberObject(0), mcid_parent_refs])}
        )
        struct_root = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/StructTreeRoot"),
                NameObject("/K"): ArrayObject([doc_ref]),
                NameObject("/ParentTree"): writer._add_object(parent_tree),
                NameObject("/ParentTreeNextKey"): NumberObject(1),
            }
        )
        struct_root_ref = writer._add_object(struct_root)
        doc_elem[NameObject("/P")] = struct_root_ref
        writer._root_object[NameObject("/StructTreeRoot")] = struct_root_ref
        page[NameObject("/Contents")] = writer._add_object(
            _make_content_stream("\n".join(stream_cmds) + "\n")
        )
        if annots:
            page[NameObject("/Annots")] = annots

        buf = io.BytesIO()
        writer.write(buf)
        buf.seek(0)
        return PdfReader(buf)

    def test_real_toc_and_compound_noun_false_positives_rejected(self) -> None:
        """Regression fixture for adjacent TOC entries and cross-block compound-noun false positives."""
        zh_reader = self._build_tagged_unicode_fixture_pdf(
            [
                # Adjacent ZH TOC /LI entries ending in '检索表' / '总表' / '全景图'
                ("/LI", [(56.0, 770.0, "0.3.1 核心定理与符号检索表", "ch-ch00-sec-0-3-1")]),
                ("/LI", [(56.0, 754.0, "0.3.2 18 道零 GPU 自检题", "ch-ch00-sec-0-3-2")]),
                ("/LI", [(56.0, 736.0, "12.6.1 全章工程失效边界速查总表", "ch-ch12-sec-12-6-1")]),
                ("/LI", [(56.0, 720.0, "12.6.2 18 道零 GPU 习题", "ch-ch12-sec-12-6-2")]),
                ("/LI", [(56.0, 702.0, "14.4.7 评测基准全景图", "ch-ch14-sec-14-4-7")]),
                ("/LI", [(56.0, 686.0, "14.5 选型决策树", "ch-ch14-sec-14-5")]),
                # Table header /TH -> row 1 /TD and adjacent row /TD -> /TD
                ("/TH", [(60.0, 640.0, "配图", None)]),
                ("/TD", [(60.0, 622.0, "2 张", None)]),
                ("/TD", [(60.0, 590.0, "轨道地铁图与全书地图", None)]),
                ("/TD", [(60.0, 572.0, "1 张免安装试听", None)]),
                ("/TD", [(60.0, 540.0, "四轨地铁图", None)]),
                ("/TD", [(60.0, 522.0, "15 分钟入门实验信号流", None)]),
                # Heading /H3 -> prose /P starting with 4-digit year range
                ("/H3", [(56.0, 480.0, "9.5.1 五阶段渐进预训练课程与旗舰全模态蓝图", None)]),
                ("/P", [(56.0, 460.0, "2024～2026 年的工业实践表明", None)]),
                # Mid-line inline math SVG gap inside a single /P (non-rightmost segment on y=420)
                (
                    "/P",
                    [
                        (56.0, 420.0, "题目：在词表", None),
                        (250.0, 420.0, "tokens = [1, 2, 3,", None),
                        (56.0, 404.0, "6, 5]中计算概率", None),
                    ],
                ),
            ]
        )
        self.assertEqual(build_pdf.find_pdf_orphan_reference_wraps(zh_reader, english=False), [])
        build_pdf.validate_pdf_no_orphan_wraps(zh_reader, english=False)

        en_reader = self._build_tagged_unicode_fixture_pdf(
            [
                # EN TOC dotted-section patterns + /TH -> /TD Track header
                ("/LI", [(56.0, 770.0, "6. Ten Conceptual Threads Connecting All 25 Chapters", "ch-overview-sec-6")]),
                ("/LI", [(56.0, 754.0, "7. Local Reproduction & Complete 18-Chapter Audio Map", "ch-overview-sec-7")]),
                ("/LI", [(56.0, 736.0, "12.6.1 Chapter Engineering Failure-Boundary Reference Table", "ch-ch12-sec-12-6-1")]),
                ("/LI", [(56.0, 720.0, "12.6.2 18 Zero-GPU Exercises", "ch-ch12-sec-12-6-2")]),
                ("/LI", [(56.0, 702.0, "18.6.1 Chapter-Wide Core Mechanism Failure-Boundary Table", "ch-ch18-sec-18-6-1")]),
                ("/LI", [(56.0, 686.0, "18.6.2 Twelve Zero-GPU Exercises", "ch-ch18-sec-18-6-2")]),
                ("/LI", [(56.0, 668.0, "20.1.2 Cross-Disciplinary High-Collision Symbol Reference Table", "ch-app-a-20-1-2")]),
                ("/LI", [(56.0, 652.0, "20.1.3 Six-Domain Stratified Symbol Reference Handbook", "ch-app-a-20-1-3")]),
                ("/LI", [(56.0, 634.0, "21.3.1 Core Quantitative Triage Equations", "ch-app-b-21-3-1")]),
                ("/LI", [(56.0, 618.0, "21.3.2 Master Six-Layer Voice and Omni Triage Table", "ch-app-b-21-3-2")]),
                ("/TH", [(60.0, 570.0, "Track", None)]),
                ("/TD", [(60.0, 552.0, "A - Continuous Diffusion", None)]),
            ]
        )
        self.assertEqual(build_pdf.find_pdf_orphan_reference_wraps(en_reader, english=True), [])
        build_pdf.validate_pdf_no_orphan_wraps(en_reader, english=True)

        # Even untagged raw coordinate fallback must reject TOC dotted sections & compound nouns
        untagged_toc_coords = [
            (56.0, 770.0, "0.3.1 核心定理与符号检索表"),
            (56.0, 754.0, "0.3.2 18 道零 GPU 自检题"),
            (56.0, 720.0, "6. Ten Conceptual Threads Connecting All 25 Chapters"),
            (56.0, 704.0, "7. Local Reproduction"),
            (56.0, 670.0, "12.6.1 Failure-Boundary Reference Table"),
            (56.0, 654.0, "12.6.2 18 Zero-GPU Exercises"),
            (56.0, 620.0, "21.3.1 Core Quantitative Triage Equations"),
            (56.0, 604.0, "21.3.2 Master Six-Layer Voice Triage Table"),
        ]
        self.assertEqual(build_pdf.find_pdf_orphan_reference_wraps(untagged_toc_coords), [])

    def test_mutation_real_narrow_cell_and_same_link_orphan_wraps_bite(self) -> None:
        """Positive mutation-bite test: intra-cell /TD, prose /P, range-link, and same-dest TOC wraps MUST fail."""
        zh_mutated = self._build_tagged_unicode_fixture_pdf(
            [
                ("/TD", [(60.0, 760.0, "第 13", None), (60.0, 746.0, "章", None)]),
                ("/TD", [(60.0, 710.0, "DualCodec 表", None), (60.0, 696.0, "3", None)]),
                ("/P", [(60.0, 660.0, "实验结果印证了图", None), (60.0, 646.0, "37(a) 的结论", "fig-37")]),
                # Multi-anchor range split ('图 136～' / '137') has two distinct link targets and MUST bite
                ("/TD", [(60.0, 610.0, "图 136～", "ch-ch18-fig-136"), (60.0, 596.0, "137", "ch-ch18-fig-137")]),
                ("/P", [(60.0, 560.0, "定量汇总如表", None), (60.0, 546.0, "3 列出了关键指标", None)]),
                ("/TD", [(60.0, 510.0, "关卡", None), (60.0, 496.0, "1A", None)]),
            ]
        )
        zh_hits = build_pdf.find_pdf_orphan_reference_wraps(zh_mutated, english=False)
        self.assertEqual(
            zh_hits,
            [
                (1, "第 13", "章"),
                (1, "表", "3"),
                (1, "图", "37(a)"),
                (1, "图 136～", "137"),
                (1, "表", "3"),
                (1, "关卡", "1A"),
            ],
        )
        with self.assertRaises(AssertionError):
            build_pdf.validate_pdf_no_orphan_wraps(zh_mutated, english=False)

        en_mutated = self._build_tagged_unicode_fixture_pdf(
            [
                ("/TD", [(60.0, 760.0, "Ch.", None), (60.0, 746.0, "13", None)]),
                ("/TD", [(60.0, 710.0, "SAC Table", None), (60.0, 696.0, "1", None)]),
                ("/P", [(60.0, 660.0, "See Figure", None), (60.0, 646.0, "97 for details", "fig-97")]),
                ("/P", [(60.0, 610.0, "From Eqs.", None), (60.0, 596.0, "(2-12) and (2-13)", "eq-2-12")]),
                ("/TD", [(60.0, 560.0, "Chapters", None), (60.0, 546.0, "11–12", None)]),
                # Single wrapped TOC entry sharing the SAME destination (/Dest /ch-ch13) MUST bite
                ("/LI", [(56.0, 510.0, "Overview of Ch.", "ch-ch13"), (56.0, 496.0, "13 Systems", "ch-ch13")]),
            ]
        )
        en_hits = build_pdf.find_pdf_orphan_reference_wraps(en_mutated, english=True)
        self.assertEqual(
            en_hits,
            [
                (1, "Ch.", "13"),
                (1, "Table", "1"),
                (1, "Figure", "97"),
                (1, "Eqs.", "(2-12)"),
                (1, "Chapters", "11–12"),
                (1, "Ch.", "13"),
            ],
        )
        with self.assertRaises(AssertionError):
            build_pdf.validate_pdf_no_orphan_wraps(en_mutated, english=True)

    def test_v3_inline_code_and_cross_tag_short_references_protected(self) -> None:
        """Regression test for inline <code> and cross-tag short-reference wrapping."""
        zh_html = (
            "<p>其中 <code>图 155</code>～<code>图 164</code> 与 <code>图 165</code>～<code>图 167</code>，"
            "单处 <code>图 70(b)</code>、<code>→ 第 14 章</code>，"
            "公式 <code>(0-11)</code>、式 <code>(22-22)</code>、"
            "第 <code>46</code> 步、第 <strong><code>48</code></strong> 帧、第 <code>1</code> 轮。</p>"
            "<table><tr><td>"
            '<a href="#ch-ch10">第 10 章</a> · '
            '<a href="#manifest-ch10"><code>ch10 清单</code></a> · <code>ch19 清单</code>'
            "</td></tr></table>"
            "<pre><code>第 13 章 / ch10 清单</code></pre>"
            "<p>CLI: <code>python3 cli_runner.py --stage 1</code>, <code>stage_1_loss</code>, "
            "<code>ch10_sft.py</code>, <code>$x_1$</code></p>"
        )
        zh_out = build_pdf.protect_pdf_short_references(zh_html, english=False)
        self.assertIn('<span class="tutorial-nowrap-ref"><code>图 155</code>～<code>图 164</code></span>', zh_out)
        self.assertIn('<span class="tutorial-nowrap-ref"><code>图 165</code>～<code>图 167</code></span>', zh_out)
        self.assertIn('<code class="tutorial-nowrap-ref">图 70(b)</code>', zh_out)
        self.assertIn('<code class="tutorial-nowrap-ref">→ 第 14 章</code>', zh_out)
        self.assertIn('<span class="tutorial-nowrap-ref">公式 <code>(0-11)</code></span>', zh_out)
        self.assertIn('<span class="tutorial-nowrap-ref">式 <code>(22-22)</code></span>', zh_out)
        self.assertIn('<span class="tutorial-nowrap-ref">第 <code>46</code> 步</span>', zh_out)
        self.assertIn('<span class="tutorial-nowrap-ref">第 <strong><code>48</code></strong> 帧</span>', zh_out)
        self.assertIn('<span class="tutorial-nowrap-ref">第 <code>1</code> 轮</span>', zh_out)
        self.assertIn('<code class="tutorial-nowrap-ref">ch10 清单</code>', zh_out)
        self.assertIn('<code class="tutorial-nowrap-ref">ch19 清单</code>', zh_out)
        # Real code/CLI/pre/identifiers untouched
        self.assertIn("<pre><code>第 13 章 / ch10 清单</code></pre>", zh_out)
        self.assertIn("<code>python3 cli_runner.py --stage 1</code>", zh_out)
        self.assertIn("<code>stage_1_loss</code>", zh_out)
        self.assertIn("<code>ch10_sft.py</code>", zh_out)
        self.assertIn("<code>$x_1$</code>", zh_out)
        self.assertEqual(zh_out, build_pdf.protect_pdf_short_references(zh_out, english=False))

        en_html = (
            "<p><code>Fig. 155</code>–<code>Fig. 164</code>, <code>Figure 70(b)</code>, "
            "<code>Lab 1</code>, <code>Ch 0–2</code>, <code>→ Chapter 14</code>, "
            "Eq. <code>0-14</code>, Equation <code>(0-11)</code>, Eq. <code>4-28</code>–<code>4-29</code>, "
            "<code>γ = 1.25 (Eq. 7-18 α = -0.25)</code>.</p>"
            "<table><tr><td>"
            '<a href="#manifest-ch00"><code>ch00 Manifest</code></a> · <code>ch19 Manifest</code>'
            "</td></tr></table>"
            "<pre><code>ch00 Manifest / Ch. 13</code></pre>"
            "<p><code>ch00_manifest.json</code>, <code>--chapter 1</code></p>"
        )
        en_out = build_pdf.protect_pdf_short_references(en_html, english=True)
        self.assertIn('<span class="tutorial-nowrap-ref"><code>Fig. 155</code>–<code>Fig. 164</code></span>', en_out)
        self.assertIn('<code class="tutorial-nowrap-ref">Figure 70(b)</code>', en_out)
        self.assertIn('<code class="tutorial-nowrap-ref">Lab 1</code>', en_out)
        self.assertIn('<code class="tutorial-nowrap-ref">Ch 0–2</code>', en_out)
        self.assertIn('<code class="tutorial-nowrap-ref">→ Chapter 14</code>', en_out)
        self.assertIn('<span class="tutorial-nowrap-ref">Eq. <code>0-14</code></span>', en_out)
        self.assertIn('<span class="tutorial-nowrap-ref">Equation <code>(0-11)</code></span>', en_out)
        self.assertIn('<span class="tutorial-nowrap-ref">Eq. <code>4-28</code>–<code>4-29</code></span>', en_out)
        self.assertIn('<code>γ = 1.25 (<span class="tutorial-nowrap-ref">Eq. 7-18</span> α = -0.25)</code>', en_out)
        self.assertIn('<code class="tutorial-nowrap-ref">ch00 Manifest</code>', en_out)
        self.assertIn('<code class="tutorial-nowrap-ref">ch19 Manifest</code>', en_out)
        self.assertIn("<pre><code>ch00 Manifest / Ch. 13</code></pre>", en_out)
        self.assertIn("<code>ch00_manifest.json</code>", en_out)
        self.assertIn("<code>--chapter 1</code>", en_out)
        self.assertEqual(en_out, build_pdf.protect_pdf_short_references(en_out, english=True))

    def test_gongshi_atomic_no_orphan_gong_and_subfig_suffix_bound(self) -> None:
        zh_html = (
            '<p>参见公式 (0-11) 与 公式 <a class="eq-ref" href="#e1">(2-12)</a> '
            '及 <a class="fig-ref" href="#ch-ch04-fig-103">图 103</a>(b)。</p>'
        )
        zh_out = build_pdf.protect_pdf_short_references(zh_html, english=False)
        self.assertNotIn('公<span class="tutorial-nowrap-ref">式', zh_out)
        self.assertIn('<span class="tutorial-nowrap-ref">公式 (0-11)</span>', zh_out)
        self.assertIn('<span class="tutorial-nowrap-ref">公式 <a class="eq-ref" href="#e1">(2-12)</a></span>', zh_out)
        self.assertIn(
            '<span class="tutorial-nowrap-ref"><a class="fig-ref" href="#ch-ch04-fig-103">图 103</a>(b)</span>',
            zh_out,
        )
        self.assertEqual(zh_out, build_pdf.protect_pdf_short_references(zh_out, english=False))

        en_html = '<p>See <a class="fig-ref" href="#ch-ch04-fig-103">Figure 103</a>(b).</p>'
        en_out = build_pdf.protect_pdf_short_references(en_html, english=True)
        self.assertIn(
            '<span class="tutorial-nowrap-ref"><a class="fig-ref" href="#ch-ch04-fig-103">Figure 103</a>(b)</span>',
            en_out,
        )
        self.assertEqual(en_out, build_pdf.protect_pdf_short_references(en_out, english=True))

        # Validator MUST continue catching every real v3 wrap pattern + orphan '公' / '公式' splits
        v3_zh_pdf = self._build_tagged_unicode_fixture_pdf(
            [
                ("/P", [(60.0, 760.0, "加 图", None), (60.0, 746.0, "155 共 99 张", None)]),
                ("/P", [(60.0, 720.0, "与 图", None), (60.0, 706.0, "167 共 70 张", None)]),
                ("/TD", [(60.0, 680.0, "ch10清", "u1"), (60.0, 666.0, "单", "u1")]),
                ("/TD", [(60.0, 640.0, "ch19清", "u2"), (60.0, 626.0, "单", "u2")]),
                ("/P", [(60.0, 600.0, "参见公", None), (60.0, 586.0, "式 (0-11)", None)]),
                ("/P", [(60.0, 560.0, "参见公式", None), (60.0, 546.0, "(0-11)", None)]),
            ]
        )
        self.assertEqual(
            build_pdf.find_pdf_orphan_reference_wraps(v3_zh_pdf, english=False),
            [
                (1, "图", "155"),
                (1, "图", "167"),
                (1, "ch10清", "单"),
                (1, "ch19清", "单"),
                (1, "公", "式 (0-11)"),
                (1, "公式", "(0-11)"),
            ],
        )
        v3_en_pdf = self._build_tagged_unicode_fixture_pdf(
            [
                ("/TD", [(60.0, 760.0, "ch00", "m0"), (60.0, 746.0, "Manifest", "m0")]),
                ("/TD", [(60.0, 720.0, "ch19", "m19"), (60.0, 706.0, "Manifest", "m19")]),
            ]
        )
        self.assertEqual(
            build_pdf.find_pdf_orphan_reference_wraps(v3_en_pdf, english=True),
            [(1, "ch00", "Manifest"), (1, "ch19", "Manifest")],
        )

    def test_pdf_css_and_js_descendant_code_and_summin_clamp_contracts(self) -> None:
        css = build_pdf.PDF_CSS
        for sel in (
            "code.tutorial-nowrap-ref",
            ".tutorial-nowrap-ref code",
            "td code.tutorial-nowrap-ref",
            "td .tutorial-nowrap-ref code",
        ):
            self.assertIn(sel, css, f"Missing high-specificity CSS selector {sel!r} in PDF_CSS")

        js_src = (ROOT / "scripts" / "pdf_math.js").read_text(encoding="utf-8")
        self.assertIn("lockNowrapElements", js_src)
        self.assertIn("token.querySelector(NOWRAP_SEL)", js_src)
        self.assertIn("sumMin > maxW", js_src)

    def test_fail_closed_full_wrap_diagnostics_and_snapshot_preservation(self) -> None:
        import argparse
        import os
        from unittest.mock import patch

        # 1. All 19 wraps must be shown without [:10] truncation
        nineteen_blocks = [
            ("/TD", [(60.0, 800.0 - idx * 32.0, f"ch{idx:02d}", None), (60.0, 788.0 - idx * 32.0, "Manifest", None)])
            for idx in range(19)
        ]
        reader_19 = self._build_tagged_unicode_fixture_pdf(nineteen_blocks)
        with self.assertRaises(AssertionError) as ctx:
            build_pdf.validate_pdf_no_orphan_wraps(reader_19, english=True)
        msg = str(ctx.exception)
        self.assertIn("19 orphan short-reference wrap(s)", msg)
        self.assertIn("'ch00' / 'Manifest'", msg)
        self.assertIn("'ch18' / 'Manifest'", msg)

        # 2. publish_edition fail-closed snapshot to OMNI_PDF_DIAG_DIR while leaving target untouched
        with tempfile.TemporaryDirectory() as tmpd:
            tpath = Path(tmpd)
            stage_dir = tpath / "stage_dist"
            diag_dir = tpath / "diag_out"
            stage_dir.mkdir()
            manifest = dict(load_manifest())
            v3_active = is_v3_active(manifest)
            sentinel_name = "omni-lm-tutorial-vol0.pdf" if v3_active else "omni-lm-tutorial.pdf"
            sentinel_target = stage_dir / sentinel_name
            sentinel_bytes = b"%PDF-1.4\n%OLD-DEC16-SENTINEL\n%%EOF\n"
            sentinel_target.write_bytes(sentinel_bytes)

            args = argparse.Namespace(
                html_only=False,
                fast=False,
                skip_if_unchanged=False,
                min_pages=1,
                stage_directory=stage_dir,
            )
            html_str = (
                '<!doctype html><html lang="zh-CN"><head>'
                '<meta name="tutorial-source-digest" content="111111111111">'
                '<meta name="tutorial-build-date" content="2026-12-20">'
                "</head><body>ok</body></html>"
            )
            ident = html_input_identity(html_str.encode("utf-8"))

            def fake_chrome(_html_p: Path, raw_p: Path) -> None:
                raw_p.write_bytes(b"%PDF-1.4\n%RAW-CHROME\n%%EOF\n")

            def fake_failing_postprocess(raw_p: Path, val_p: Path, **_kw: Any) -> dict[str, Any]:
                val_p.write_bytes(b"%PDF-1.4\n%FAILED-VALIDATED-SNAPSHOT\n%%EOF\n")
                raise AssertionError("synthetic orphan wrap failure")

            with (
                patch.dict(os.environ, {"OMNI_PDF_DIAG_DIR": str(diag_dir)}),
                patch.object(build_pdf, "print_pdf_with_chrome", fake_chrome),
                patch.object(build_pdf, "require_unchanged_pdf_input", lambda *a, **k: None),
                patch.object(build_pdf, "postprocess_and_validate_pdf", fake_failing_postprocess),
            ):
                with self.assertRaises(AssertionError):
                    build_pdf.publish_edition(
                        args, manifest, ident, html_str, [], "zh", lambda: "111111111111"
                    )

            # Publication MUST stay fail-closed (sentinel dist file byte-identical), while diag snapshot is saved!
            self.assertEqual(sentinel_target.read_bytes(), sentinel_bytes)
            expected_diag_name = "omni_pdf_failed_zh_vol0.pdf" if v3_active else "omni_pdf_failed_zh.pdf"
            saved_snap = diag_dir / expected_diag_name
            self.assertTrue(saved_snap.is_file(), f"Expected fail-closed diagnostic PDF snapshot {saved_snap} in OMNI_PDF_DIAG_DIR")
            self.assertEqual(saved_snap.read_bytes(), b"%PDF-1.4\n%FAILED-VALIDATED-SNAPSHOT\n%%EOF\n")


class TestCompiledReleasePdfContracts(unittest.TestCase):
    """Live release PDF contract checks adapting to `pdf_delivery_mode` (`local` vs `release-manifest`), zero skips."""

    ZH_PDF = ROOT / "dist" / "omni-lm-tutorial.pdf"
    EN_PDF = ROOT / "dist" / "omni-lm-tutorial-en.pdf"
    PDF_MANIFEST_PATH = ROOT / "dist" / "PDF_MANIFEST.json"

    _REQUIRED_VOLUME_ENTRY_FIELDS = frozenset({
        "id",
        "file",
        "path",
        "lang",
        "volume",
        "role",
        "title",
        "bytes",
        "sha256",
        "pages",
        "source_digest",
        "html_input_sha256",
        "build_date",
        "creator",
    })

    def _require_release_pdfs(self) -> None:
        self.assertTrue(self.ZH_PDF.is_file(), f"Missing release PDF: {self.ZH_PDF}")
        self.assertTrue(self.EN_PDF.is_file(), f"Missing release PDF: {self.EN_PDF}")

    def _validate_pdf_manifest_contract(
        self,
        manifest_path: Path,
        book_manifest: dict[str, Any],
        *,
        expected_mode: str | None = None,
        root_dir: Path = ROOT,
    ) -> dict[str, Any]:
        """Validate dist/PDF_MANIFEST.json schema, volume coverage, digests, size/page gates, and cached files."""
        self.assertTrue(manifest_path.is_file(), f"Missing PDF delivery manifest: {manifest_path}")
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertIsInstance(payload, dict)

        for top_key in ("schema_version", "mode", "edition", "count", "volumes"):
            self.assertIn(top_key, payload, f"PDF_MANIFEST.json missing top-level key {top_key!r}")
        self.assertIsInstance(payload["schema_version"], str)
        self.assertTrue(payload["schema_version"].strip())
        mode = str(payload["mode"])
        self.assertIn(mode, {"local", "release-manifest"})
        if expected_mode is not None:
            self.assertEqual(mode, expected_mode)
        volumes = payload["volumes"]
        self.assertIsInstance(volumes, list)
        self.assertGreater(len(volumes), 0, "PDF_MANIFEST.json must list at least one volume")
        self.assertEqual(payload["count"], len(volumes))

        seen_ids: set[str] = set()
        by_lang_vol: dict[tuple[str, str], dict[str, Any]] = {}
        active_vols = active_volume_keys(book_manifest)

        for entry in volumes:
            self.assertIsInstance(entry, dict)
            missing = self._REQUIRED_VOLUME_ENTRY_FIELDS - set(entry.keys())
            self.assertEqual(missing, set(), f"PDF_MANIFEST entry {entry.get('id')!r} missing fields: {sorted(missing)}")

            eid = str(entry["id"])
            self.assertNotIn(eid, seen_ids, f"Duplicate entry id in PDF_MANIFEST.json: {eid!r}")
            seen_ids.add(eid)

            lang = str(entry["lang"])
            self.assertIn(lang, {"zh", "en"})
            role = str(entry["role"])
            self.assertIn(role, {"volume", "compat_default"})
            vol_key = str(entry["volume"])
            self.assertEqual(Path(str(entry["path"])).name, str(entry["file"]))
            self.assertTrue(str(entry["file"]).endswith(".pdf"))
            self.assertRegex(str(entry["sha256"]), r"^[0-9a-f]{64}$")
            self.assertRegex(str(entry["source_digest"]), r"^[0-9a-f]{12,}$")
            self.assertRegex(str(entry["html_input_sha256"]), r"^[0-9a-f]{64}$")
            self.assertRegex(str(entry["build_date"]), r"^\d{4}-\d{2}-\d{2}$")

            try:
                gates = volume_pdf_gates(book_manifest, vol_key)
            except KeyError:
                gates = {"max_bytes": MAX_RELEASE_PDF_BYTES, "min_pages": 1}

            max_bytes = min(MAX_RELEASE_PDF_BYTES, int(gates.get("max_bytes", MAX_RELEASE_PDF_BYTES)))
            size_val = entry["bytes"]
            self.assertIsInstance(size_val, int)
            self.assertGreater(size_val, 0)
            self.assertLess(size_val, max_bytes, f"{entry['file']} exceeds max_bytes ({size_val} >= {max_bytes})")

            pages_val = entry["pages"]
            self.assertIsInstance(pages_val, int)
            self.assertGreater(pages_val, 0)
            if is_v3_active(book_manifest) and "min_pages" in gates:
                self.assertGreaterEqual(
                    pages_val,
                    int(gates["min_pages"]),
                    f"{entry['file']} below volume min_pages ({pages_val} < {gates['min_pages']})",
                )

            if role == "volume":
                by_lang_vol[(lang, vol_key)] = entry

            # Whenever a local PDF cache exists for this entry, verify exact size and SHA-256 parity
            local_file = root_dir / str(entry["path"])
            if local_file.is_file():
                actual_bytes = local_file.read_bytes()
                self.assertEqual(len(actual_bytes), size_val, f"Size mismatch for cached {local_file.name}")
                self.assertEqual(
                    hashlib.sha256(actual_bytes).hexdigest(),
                    str(entry["sha256"]),
                    f"SHA-256 mismatch for cached {local_file.name}",
                )

        if active_vols:
            for vk in active_vols:
                self.assertIn(("zh", vk), by_lang_vol, f"PDF_MANIFEST.json missing zh entry for volume {vk!r}")
                self.assertIn(("en", vk), by_lang_vol, f"PDF_MANIFEST.json missing en entry for volume {vk!r}")
        zh_vol_count = sum(1 for (lg, _vk) in by_lang_vol if lg == "zh")
        en_vol_count = sum(1 for (lg, _vk) in by_lang_vol if lg == "en")
        self.assertEqual(zh_vol_count, en_vol_count, "ZH and EN volume counts in PDF_MANIFEST.json must match")
        return payload

    def _discover_release_context(self) -> tuple[dict[str, Any], str, dict[str, Any] | None, list[dict[str, Any]]]:
        """Return `(book_manifest, delivery_mode, pdf_manifest_payload, cached_entries)`."""
        book_manifest = load_manifest()
        mode = pdf_delivery_mode(book_manifest)
        pdf_manifest: dict[str, Any] | None = None
        if mode == "release-manifest":
            pdf_manifest = self._validate_pdf_manifest_contract(
                self.PDF_MANIFEST_PATH,
                book_manifest,
                expected_mode="release-manifest",
            )
            cached: list[dict[str, Any]] = []
            seen_paths: set[Path] = set()
            for entry in pdf_manifest["volumes"]:
                p = ROOT / str(entry["path"])
                if p.is_file() and p.resolve() not in seen_paths:
                    seen_paths.add(p.resolve())
                    cached.append({**entry, "local_path": p})
            return book_manifest, mode, pdf_manifest, cached

        # mode == "local"
        self._require_release_pdfs()
        if self.PDF_MANIFEST_PATH.is_file():
            pdf_manifest = self._validate_pdf_manifest_contract(
                self.PDF_MANIFEST_PATH,
                book_manifest,
                expected_mode="local",
            )
        default_vol = (active_volume_keys(book_manifest) or [build_pdf.DEFAULT_PDF_VOLUME])[0]
        local_entries = [
            {"lang": "zh", "volume": default_vol, "role": "compat_default", "local_path": self.ZH_PDF},
            {"lang": "en", "volume": default_vol, "role": "compat_default", "local_path": self.EN_PDF},
        ]
        return book_manifest, mode, pdf_manifest, local_entries

    def _build_synthetic_regression_pdf(self, tmp_dir: Path, *, lang: str = "en") -> tuple[Path, Any]:
        """Build a full postprocessed synthetic PDF for release-manifest cache-free regression checks."""
        manifest = dict(load_manifest())
        end_banner = "End of Monograph - Synthetic Release Regression"
        if lang == "en":
            manifest["monograph_end_banner_en"] = end_banner
        else:
            manifest["monograph_end_banner_zh"] = end_banner
        raw_pdf = build_synthetic_tagged_raw_pdf(tmp_dir / f"raw_{lang}.pdf", end_banner=end_banner)
        out_pdf = tmp_dir / f"release_{lang}.pdf"
        raw_html = (
            f'<!doctype html><html lang="{lang}"><head>'
            '<meta name="tutorial-source-digest" content="abcdef012345">'
            f'<meta name="tutorial-build-date" content="{edition_cutoff_date(manifest)}">'
            "</head><body>"
            f"${SAMPLE_MATH_TEXT}$"
            "</body></html>"
        )
        html_text = build_pdf.label_pdf_math_sources(raw_html)
        identity = html_input_identity(html_text.encode("utf-8"))
        build_pdf.postprocess_and_validate_pdf(
            raw_pdf,
            out_pdf,
            html_text=html_text,
            outline=SYNTHETIC_OUTLINE,
            identity=identity,
            manifest=manifest,
            lang=lang,
            expected_font_size=15.5,
            min_pages=10,
        )
        return out_pdf, identity

    @staticmethod
    def _flatten_pdf_outline_titles(outline_nodes: Any) -> list[str]:
        raw_titles: list[str] = []

        def _walk(nodes: Any) -> None:
            for node in nodes:
                if isinstance(node, list):
                    _walk(node)
                else:
                    title = str(getattr(node, "title", "") or node.get("/Title", ""))
                    if title:
                        raw_titles.append(title)

        _walk(outline_nodes)
        return raw_titles

    def test_release_pdf_size_and_metadata_digests(self) -> None:
        book_manifest, mode, _pdf_manifest, cached = self._discover_release_context()
        if mode == "release-manifest" and not cached:
            with tempfile.TemporaryDirectory() as tmpd:
                syn_pdf, ident = self._build_synthetic_regression_pdf(Path(tmpd), lang="en")
                self.assertLess(syn_pdf.stat().st_size, MAX_RELEASE_PDF_BYTES)
                reader = PdfReader(str(syn_pdf))
                meta = reader.metadata or {}
                self.assertRegex(str(meta.get("/BuildDate", "")), r"^\d{4}-\d{2}-\d{2}$")
                self.assertEqual(str(meta.get("/SourceDigest", "")), ident.source_digest)
                self.assertEqual(str(meta.get("/HTMLInputSHA256", "")), ident.html_sha256)
            return

        for entry in cached:
            pdf_path: Path = entry["local_path"]
            is_en = entry["lang"] == "en"
            vol_key = str(entry["volume"])
            size = pdf_path.stat().st_size
            try:
                gate_max = min(MAX_RELEASE_PDF_BYTES, int(volume_pdf_gates(book_manifest, vol_key)["max_bytes"]))
            except KeyError:
                gate_max = MAX_RELEASE_PDF_BYTES
            self.assertLess(
                size,
                gate_max,
                f"{pdf_path.name} exceeds limit ({size} >= {gate_max} bytes)",
            )
            reader = PdfReader(str(pdf_path))
            meta = reader.metadata or {}
            build_date = str(meta.get("/BuildDate", ""))
            self.assertRegex(build_date, r"^\d{4}-\d{2}-\d{2}$")
            src_digest = str(meta.get("/SourceDigest", ""))
            html_sha = str(meta.get("/HTMLInputSHA256", ""))
            self.assertRegex(src_digest, r"^[0-9a-f]{12,}$")
            self.assertRegex(html_sha, r"^[0-9a-f]{64}$")

            digest_fn = (
                (lambda v=vol_key: build_pdf_en.pdf_en_source_digest(book_manifest, volume=v))
                if is_en
                else (lambda v=vol_key: build_pdf.pdf_source_digest(book_manifest, volume=v))
            )
            html_fn = (
                (lambda bd, v=vol_key: build_pdf_en.build_combined_html_en(bd, volume=v))
                if is_en
                else (lambda bd, v=vol_key: build_pdf.build_combined_html(bd, volume=v))
            )
            # When the compiled PDF matches the current live source digest, also enforce exact HTMLInputSHA256.
            if src_digest == digest_fn():
                expected_html, _outline = html_fn(build_date)
                expected_sha = hashlib.sha256(expected_html.encode("utf-8")).hexdigest()
                self.assertEqual(html_sha, expected_sha)

    def test_release_pdf_toc_page_numbers_and_575_outlines(self) -> None:
        book_manifest, mode, _pdf_manifest, cached = self._discover_release_context()
        if mode == "release-manifest" and not cached:
            with tempfile.TemporaryDirectory() as tmpd:
                syn_pdf, _ident = self._build_synthetic_regression_pdf(Path(tmpd), lang="en")
                reader = PdfReader(str(syn_pdf))
                p2_spans = _extract_positioned_spans(reader.pages[1])
                right_nums = [t for (x, _y, t) in p2_spans if x >= 490.0 and t.isdigit()]
                self.assertGreater(len(right_nums), 0)
                verified = build_pdf.validate_pdf_toc_page_numbers(reader, SYNTHETIC_OUTLINE)
                self.assertEqual(len(verified), len(SYNTHETIC_TOC_ENTRIES))
                titles = self._flatten_pdf_outline_titles(reader.outline)
                self.assertLess(titles.index("00 Overview"), titles.index("Ch. 0 Math Foundations"))
                self.assertLess(titles.index("Ch. 0 Math Foundations"), titles.index("Ch. 1 Pretraining"))
            return

        if mode == "local" and not is_v3_active(book_manifest):
            edition_totals: list[int] = []
            for pdf_path, digest_fn, html_fn, exp_ch456 in (
                (self.ZH_PDF, build_pdf.pdf_source_digest, build_pdf.build_combined_html, ("第 4 章 · 语音识别", "第 5 章 · 语音合成", "第 6 章 · 多流")),
                (self.EN_PDF, build_pdf_en.pdf_en_source_digest, build_pdf_en.build_combined_html_en, ("Chapter 4: ASR", "Chapter 5: Text-to-Speech", "Chapter 6: Multi-Stream")),
            ):
                reader = PdfReader(str(pdf_path))
                meta = reader.metadata or {}
                build_date = str(meta.get("/BuildDate", edition_cutoff_date(book_manifest)))
                _html, outline = html_fn(build_date)
                p2_spans = _extract_positioned_spans(reader.pages[1])
                right_nums = [t for (x, _y, t) in p2_spans if x >= 490.0 and t.isdigit()]
                self.assertGreater(
                    len(right_nums),
                    0,
                    f"Expected right-aligned numeric page numbers on page 2 of {pdf_path.name}",
                )
                flat_items = build_pdf._flatten_outline_items(outline)
                expected_total = len(flat_items)
                self.assertGreaterEqual(expected_total, MIN_EXPECTED_OUTLINE_TOTAL)
                if str(meta.get("/SourceDigest", "")) == digest_fn():
                    verified = build_pdf.validate_pdf_toc_page_numbers(reader, outline)
                    expected_toc = (
                        sum(1 for lvl, *_ in flat_items if lvl <= 2)
                        if meta.get("/Volume")
                        else expected_total
                    )
                    self.assertEqual(len(verified), expected_toc)
                edition_totals.append(expected_total)

                raw_titles = self._flatten_pdf_outline_titles(reader.outline)
                joined_idx = []
                for marker in exp_ch456:
                    matches = [i for i, t in enumerate(raw_titles) if marker in t]
                    self.assertEqual(len(matches), 1, f"Expected 1 PDF bookmark matching {marker!r} in {pdf_path.name}, got {matches}")
                    joined_idx.append(matches[0])
                self.assertLess(joined_idx[0], joined_idx[1], f"Ch04 bookmark must precede Ch05 in {pdf_path.name}")
                self.assertLess(joined_idx[1], joined_idx[2], f"Ch05 bookmark must precede Ch06 in {pdf_path.name}")
            self.assertEqual(edition_totals[0], edition_totals[1], "ZH and EN PDF outline totals must match 1-to-1")
            return

        # Dynamic per-volume verification when v3 is active or cached volume PDFs exist in release-manifest mode
        per_vol_totals: dict[str, dict[str, tuple[int, int, int]]] = {}
        for entry in cached:
            pdf_path = entry["local_path"]
            lang = str(entry["lang"])
            is_en = lang == "en"
            vol_key = str(entry["volume"])
            reader = PdfReader(str(pdf_path))
            meta = reader.metadata or {}
            build_date = str(meta.get("/BuildDate", edition_cutoff_date(book_manifest)))
            if is_en:
                _html, outline = build_pdf_en.build_combined_html_en(build_date, volume=vol_key)
                live_digest = build_pdf_en.pdf_en_source_digest(book_manifest, volume=vol_key)
            else:
                _html, outline = build_pdf.build_combined_html(build_date, volume=vol_key)
                live_digest = build_pdf.pdf_source_digest(book_manifest, volume=vol_key)
            flat_items = build_pdf._flatten_outline_items(outline)
            raw_titles = self._flatten_pdf_outline_titles(reader.outline)
            try:
                gates = volume_pdf_gates(book_manifest, vol_key)
            except KeyError:
                gates = {}
            min_bm = int(gates.get("min_bookmarks", 1))
            self.assertGreaterEqual(len(raw_titles), min_bm, f"{pdf_path.name} outline below min_bookmarks ({min_bm})")
            if str(meta.get("/SourceDigest", "")) == live_digest:
                verified = build_pdf.validate_pdf_toc_page_numbers(reader, outline)
                expected_toc = (
                    sum(1 for lvl, *_ in flat_items if lvl <= 2)
                    if meta.get("/Volume")
                    else len(flat_items)
                )
                self.assertEqual(len(verified), expected_toc)
            l1_cnt = sum(1 for lvl, *_ in flat_items if lvl == 1)
            toc_cnt = sum(1 for lvl, *_ in flat_items if lvl <= 2)
            per_vol_totals.setdefault(vol_key, {})[lang] = (l1_cnt, toc_cnt, len(flat_items))
        for vol_key, lang_map in per_vol_totals.items():
            if "zh" in lang_map and "en" in lang_map:
                zh_l1, zh_toc, zh_all = lang_map["zh"]
                en_l1, en_toc, en_all = lang_map["en"]
                self.assertEqual(zh_l1, en_l1, f"ZH/EN L1 chapter outline mismatch for {vol_key}")
                self.assertEqual(zh_toc, en_toc, f"ZH/EN printed TOC (L<=2) outline mismatch for {vol_key}")
                if vol_key == "vol0_beginner_ramp":
                    self.assertLessEqual(abs(zh_all - en_all), 2, f"ZH/EN L3 outline drift >2 for {vol_key}: {zh_all} vs {en_all}")
                else:
                    self.assertEqual(zh_all, en_all, f"ZH/EN outline totals mismatch for {vol_key}")

    def test_release_pdf_zero_narrow_table_orphan_wraps(self) -> None:
        _book_manifest, mode, _pdf_manifest, cached = self._discover_release_context()
        if mode == "release-manifest" and not cached:
            # Verify in-memory tagged Unicode PDF regression (zero false positives + positive mutation bite)
            zh_clean = TestPdfNarrowTableNoWrap._build_tagged_unicode_fixture_pdf(
                [("/TD", [(60.0, 760.0, "第 13 章", None)]), ("/P", [(60.0, 720.0, "参见图 37(a) 结论", None)])]
            )
            en_clean = TestPdfNarrowTableNoWrap._build_tagged_unicode_fixture_pdf(
                [("/TD", [(60.0, 760.0, "Ch. 13", None)]), ("/P", [(60.0, 720.0, "See Figure 97 details", None)])]
            )
            self.assertEqual(build_pdf.find_pdf_orphan_reference_wraps(zh_clean, english=False), [])
            self.assertEqual(build_pdf.find_pdf_orphan_reference_wraps(en_clean, english=True), [])
            en_bad = TestPdfNarrowTableNoWrap._build_tagged_unicode_fixture_pdf(
                [("/TD", [(60.0, 760.0, "Ch.", None), (60.0, 746.0, "13", None)])]
            )
            self.assertEqual(build_pdf.find_pdf_orphan_reference_wraps(en_bad, english=True), [(1, "Ch.", "13")])
            return

        for entry in cached:
            pdf_path: Path = entry["local_path"]
            is_en = entry["lang"] == "en"
            reader = PdfReader(str(pdf_path))
            wraps = build_pdf.find_pdf_orphan_reference_wraps(reader, english=is_en)
            self.assertEqual(
                wraps,
                [],
                f"Orphan short-reference wraps found in {pdf_path.name}: {wraps[:15]}",
            )

    def test_release_pdf_phase2_to_4_prose_spot_checks(self) -> None:
        book_manifest, mode, _pdf_manifest, cached = self._discover_release_context()
        if mode == "release-manifest" and not cached:
            # In cache-free release-manifest mode, validate sparse-page gate against an in-memory PDF fixture
            clean_reader = TestPdfNarrowTableNoWrap._build_tagged_unicode_fixture_pdf(
                [("/P", [(56.0, 740.0, "Non-sparse regression page " * 10, None)])]
            )
            sparse_reader = TestPdfNarrowTableNoWrap._build_tagged_unicode_fixture_pdf(
                [("/P", [(56.0, 740.0, "orphan line", None)])]
            )
            self.assertFalse(build_pdf.pdf_page_is_sparse(clean_reader.pages[0].extract_text() or "", 0, 10))
            self.assertTrue(build_pdf.pdf_page_is_sparse(sparse_reader.pages[0].extract_text() or "", 0, 10))
        else:
            texts_by_lang: dict[str, list[str]] = {"zh": [], "en": []}
            for entry in cached:
                pdf_path: Path = entry["local_path"]
                label = str(entry["lang"]).upper()
                rdr = PdfReader(str(pdf_path))
                sparse_hits: list[int] = []
                page_texts: list[str] = []
                formula_idx = None
                for pno, page in enumerate(rdr.pages, 1):
                    ptxt = page.extract_text() or ""
                    page_texts.append(ptxt)
                    # Only inspect embedded images / formula nodes when text alone looks sparse (page_no > 5 & 0 < visible < 120)
                    if not build_pdf.pdf_page_is_sparse(ptxt, 0, pno):
                        continue
                    img_cnt = len(page.images)
                    assess = ptxt
                    if img_cnt == 0:
                        if formula_idx is None:
                            formula_idx = build_pdf.pdf_formula_index(rdr)
                        f_speech = build_pdf.pdf_formula_page_text(rdr, pno - 1, formula_idx.get(pno - 1, []))
                        if not ptxt.strip() or len(re.sub(r"\s+", "", f_speech)) >= 320:
                            assess = ptxt + "\n" + f_speech
                    if build_pdf.pdf_page_is_sparse(assess, img_cnt, pno):
                        sparse_hits.append(pno)
                vol_key = str(entry.get("volume", ""))
                if is_v3_active(book_manifest) and vol_key == "vol7_workbook_appendices":
                    # Vol.7 binds 38 standalone workbooks + capstones + 3 appendices (42 forced page breaks):
                    # enforce zero blank/corrupt pages (>=40 visible chars) and cap trailing overflow pages at <=2.
                    self.assertLessEqual(
                        len(sparse_hits),
                        2,
                        f"{label} Vol.7 PDF ({pdf_path.name}) exceeds <=2 trailing workbook overflow pages: {sparse_hits}",
                    )
                    for pno in sparse_hits:
                        vis_len = len(re.sub(r"\s+", "", page_texts[pno - 1]))
                        self.assertGreaterEqual(
                            vis_len,
                            40,
                            f"{label} Vol.7 PDF ({pdf_path.name}) p.{pno} looks blank/corrupted ({vis_len} chars)",
                        )
                else:
                    self.assertEqual(
                        sparse_hits,
                        [],
                        f"{label} release PDF ({pdf_path.name}) contains sparse orphan pages (<120 chars, 0 images): {sparse_hits}",
                    )
                texts_by_lang[str(entry["lang"])].append("\n".join(page_texts))

            if not is_v3_active(book_manifest):
                for label, chunks in (("ZH", texts_by_lang["zh"]), ("EN", texts_by_lang["en"])):
                    if not chunks:
                        continue
                    text = "\n".join(chunks)
                    self.assertTrue(
                        ("6-22" in text) or ("6-28" in text) or ("6-3" in text),
                        f"Missing Ch06 equation anchor in {label} PDF",
                    )
                    self.assertTrue(
                        ("4-2" in text) or ("4-15" in text),
                        f"Missing Ch04 ASR equation anchor in {label} PDF",
                    )
                    self.assertIn("5-24", text, f"Missing Ch05 TTS equation (5-24) in {label} PDF")
                    self.assertIn("DuplexPO", text, f"Missing Ch10 DuplexPO micro-bridge in {label} PDF")
                    self.assertTrue(
                        ("importance sampling" in text.lower())
                        or ("重要性采样" in text)
                        or ("非对称 KL" in text)
                        or ("asymmetric kl" in text.lower()),
                        f"Missing 00_math core mathematical foundation prose in {label} PDF",
                    )
                    for cli_entry in ("first_omni_lab", "omni_lab.py"):
                        self.assertIn(cli_entry, text, f"Missing CLI entrypoint {cli_entry!r} in {label} PDF")

        # Phase 4 '--mode student' & '--check-student' workbench guide lives in Handbook HB-05
        # (linked from the PDF cover/chapters and compiled into site{,_en}/research/05_exercises_audio_and_labs.html)
        for label, hb05_rel in (
            ("ZH", "site/research/05_exercises_audio_and_labs.html"),
            ("EN", "site_en/research/05_exercises_audio_and_labs.html"),
        ):
            hb05_path = ROOT / hb05_rel
            self.assertTrue(hb05_path.is_file(), f"Missing compiled HB-05 HTML: {hb05_path}")
            hb05_html = hb05_path.read_text(encoding="utf-8")
            self.assertIn("--mode student", hb05_html, f"Missing '--mode student' in {label} compiled HB-05")
            self.assertTrue(
                ("--check-student" in hb05_html) or ("omni_lab.py check" in hb05_html),
                f"Missing student verification CLI ('--check-student' / 'omni_lab.py check') in {label} compiled HB-05",
            )

    def test_release_manifest_mode_contract_and_synthetic_fallback(self) -> None:
        """Verify both live dist/PDF_MANIFEST.json and simulated cache-free `release-manifest` mode (including negative bites)."""
        book_manifest = load_manifest()
        if self.PDF_MANIFEST_PATH.is_file():
            self._validate_pdf_manifest_contract(
                self.PDF_MANIFEST_PATH,
                book_manifest,
                expected_mode=pdf_delivery_mode(book_manifest),
            )

        # Simulate a cache-free release-manifest repository state (zero local PDFs)
        with tempfile.TemporaryDirectory() as tmpd:
            tmp_root = Path(tmpd)
            dist_dir = tmp_root / "dist"
            dist_dir.mkdir()
            sim_manifest = dict(book_manifest)
            sim_manifest["pdf_delivery_mode"] = "release-manifest"
            vol_keys = active_volume_keys(sim_manifest) or [build_pdf.DEFAULT_PDF_VOLUME]

            entries = []
            for vk in vol_keys:
                gates = volume_pdf_gates(sim_manifest, vk)
                min_pages = max(10, int(gates.get("min_pages", 10)))
                for lang in ("zh", "en"):
                    fname = f"omni-lm-tutorial{'-en' if lang == 'en' else ''}-{vk}.pdf"
                    entries.append(
                        {
                            "id": f"{lang}-{vk}",
                            "file": fname,
                            "path": f"dist/{fname}",
                            "lang": lang,
                            "volume": vk,
                            "role": "volume",
                            "title": f"Simulated {lang.upper()} {vk}",
                            "bytes": 1024 * 512,
                            "sha256": "a" * 64,
                            "pages": min_pages + 5,
                            "source_digest": "0123456789ab",
                            "html_input_sha256": "b" * 64,
                            "build_date": edition_cutoff_date(sim_manifest),
                            "creator": f"scripts/build_pdf{'_en' if lang == 'en' else ''}.py",
                        }
                    )
            sim_pdf_manifest_path = dist_dir / "PDF_MANIFEST.json"
            sim_payload = {
                "schema_version": "3.0",
                "mode": "release-manifest",
                "edition": "3.0-simulated",
                "count": len(entries),
                "volumes": entries,
            }
            sim_pdf_manifest_path.write_text(json.dumps(sim_payload), encoding="utf-8")

            # Positive check: valid cache-free manifest passes cleanly
            validated = self._validate_pdf_manifest_contract(
                sim_pdf_manifest_path,
                sim_manifest,
                expected_mode="release-manifest",
                root_dir=tmp_root,
            )
            self.assertEqual(validated["count"], len(vol_keys) * 2)

            # Negative check 1: bad sha256 must fail
            bad_sha = json.loads(json.dumps(sim_payload))
            bad_sha["volumes"][0]["sha256"] = "not-a-sha256"
            sim_pdf_manifest_path.write_text(json.dumps(bad_sha), encoding="utf-8")
            with self.assertRaises(AssertionError):
                self._validate_pdf_manifest_contract(
                    sim_pdf_manifest_path,
                    sim_manifest,
                    expected_mode="release-manifest",
                    root_dir=tmp_root,
                )

            # Negative check 2: missing EN counterpart volume must fail
            asym = json.loads(json.dumps(sim_payload))
            asym["volumes"] = [v for v in asym["volumes"] if v["lang"] == "zh"]
            asym["count"] = len(asym["volumes"])
            sim_pdf_manifest_path.write_text(json.dumps(asym), encoding="utf-8")
            with self.assertRaises(AssertionError):
                self._validate_pdf_manifest_contract(
                    sim_pdf_manifest_path,
                    sim_manifest,
                    expected_mode="release-manifest",
                    root_dir=tmp_root,
                )

            # Synthetic PDF regression path executes cleanly
            syn_pdf, ident = self._build_synthetic_regression_pdf(tmp_root, lang="en")
            syn_reader = PdfReader(str(syn_pdf))
            self.assertEqual(str((syn_reader.metadata or {}).get("/HTMLInputSHA256", "")), ident.html_sha256)
            self.assertEqual(len(build_pdf.validate_pdf_toc_page_numbers(syn_reader, SYNTHETIC_OUTLINE)), len(SYNTHETIC_TOC_ENTRIES))


if __name__ == "__main__":
    unittest.main()
