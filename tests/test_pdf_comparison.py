"""Reading-order regressions with two real PDF files per comparison."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from pypdf import PdfReader, PdfWriter
from pypdf.generic import (
    ArrayObject, DecodedStreamObject, DictionaryObject, NameObject, NumberObject, TextStringObject,
)

from scripts.compare_pdf_editions import compare
from scripts.pdf_optimize import write_pdf_with_object_streams


def mapping(**values):
    return DictionaryObject({NameObject("/" + k): v for k, v in values.items()})


def numbers(*values):
    return ArrayObject(map(NumberObject, values))


class PdfComparisonTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.base = Path(folder.name)
        self.writer = PdfWriter()
        self.one = self.writer.add_blank_page(200, 300)
        self.two = self.writer.add_blank_page(200, 300)
        self.one[NameObject("/Contents")] = self.stream(b"0 0 10 20 re f\n")

    def stream(self, data, **values):
        obj = DecodedStreamObject()
        obj.update(mapping(**values))
        obj.set_data(data)
        return self.writer._add_object(obj)

    def save(self, name, packed=False):
        dest = self.base / name
        with dest.open("wb") as f:
            if packed:
                write_pdf_with_object_streams(self.writer, f)
            else:
                self.writer.write(f)
        return dest

    def check_difference(self, first, second, prefix):
        self.assertEqual(PdfReader(first).pages[0].get_contents().get_data(),
                         PdfReader(second).pages[0].get_contents().get_data())
        report = compare(first, second)
        self.assertFalse(report["byte_equal"])
        self.assertFalse(report["checked_semantics_equal"])
        self.assertTrue(report["semantic_difference"]["first"][0].startswith(prefix), report)
        return report

    def test_navigation_and_link_description(self):
        destination = ArrayObject([self.one.indirect_reference, NameObject("/FitH"), NumberObject(120)])
        action = self.writer._add_object(mapping(S=NameObject("/GoTo"), D=destination))
        link = mapping(Type=NameObject("/Annot"), Subtype=NameObject("/Link"), A=action,
                       Rect=numbers(0, 0, 10, 20), Contents=TextStringObject("Next section"))
        self.one[NameObject("/Annots")] = ArrayObject([self.writer._add_object(link)])
        original = self.save("original.pdf")
        for index, change in [(0, self.two.indirect_reference), (2, NumberObject(121))]:
            old = destination[index]
            destination[index] = change
            self.check_difference(original, self.save("target.pdf"), "page/1/annotation/0")
            destination[index] = old
        link[NameObject("/Contents")] = TextStringObject("Previous section")
        self.check_difference(original, self.save("link.pdf"), "page/1/annotation/0")

    def test_formula_speech_order_role_mapping_and_reverse_lookup(self):
        entries = ArrayObject()
        for i, text in enumerate(["x squared", "x cubed"]):
            entries.append(self.writer._add_object(mapping(
                Type=NameObject("/StructElem"), S=NameObject("/Formula"), Pg=self.one.indirect_reference,
                ActualText=TextStringObject(text), K=NumberObject(i))))
        parents = ArrayObject(entries)
        self.one[NameObject("/StructParents")] = NumberObject(0)
        tree = mapping(K=entries, ParentTree=mapping(Nums=ArrayObject([NumberObject(0), parents])))
        self.writer.root_object[NameObject("/StructTreeRoot")] = self.writer._add_object(tree)
        original = self.save("original.pdf")
        a, b = (e.get_object() for e in entries)
        speech = NameObject("/ActualText")
        a[speech], b[speech] = b[speech], a[speech]
        self.check_difference(original, self.save("speech.pdf"), "tags/K/0")
        a[speech], b[speech] = b[speech], a[speech]
        parents.reverse()
        self.check_difference(original, self.save("parents.pdf"), "parent-tree/0")
        parents.reverse()
        tree[NameObject("/RoleMap")] = mapping(Formula=NameObject("/Span"))
        self.check_difference(original, self.save("roles.pdf"), "tags/roles")

    def test_packed_object_member_and_caption_removal(self):
        figure = mapping(S=NameObject("/Figure"), Alt=TextStringObject("Two ramps"))
        ref = self.writer._add_object(figure)
        self.writer.root_object[NameObject("/StructTreeRoot")] = self.writer._add_object(mapping(K=ref))
        original = self.save("original.pdf", packed=True)
        del figure["/Alt"]
        report = self.check_difference(original, self.save("figure.pdf", packed=True), "tags/K")
        self.assertEqual(report["physical_details"][0]["kind"], "/ObjStm")
        self.assertFalse(report["physical_stream_data_equal"])
        self.assertEqual(report["semantic_difference"]["category"], "tags")
        self.assertEqual(report["packed_member_difference"]["first"]["object"], ref.idnum)

    def test_misdirected_structure_parent_and_cycle(self):
        tree = self.writer._add_object(mapping(Type=NameObject("/StructTreeRoot")))
        section = self.writer._add_object(mapping(S=NameObject("/Sect"), P=tree))
        paragraph = mapping(S=NameObject("/P"), P=section)
        section.get_object()[NameObject("/K")] = self.writer._add_object(paragraph)
        tree.get_object()[NameObject("/K")] = section
        self.writer.root_object[NameObject("/StructTreeRoot")] = tree
        original = self.save("original.pdf")
        paragraph[NameObject("/P")] = tree
        self.check_difference(original, self.save("parent.pdf"), "tags/K/K")
        paragraph[NameObject("/P")] = section
        parents = self.writer._add_object(mapping())
        parents.get_object()[NameObject("/Kids")] = ArrayObject([parents])
        tree.get_object()[NameObject("/ParentTree")] = parents
        with self.assertRaisesRegex(ValueError, "cyclic parent"):
            compare(original, self.save("cycle.pdf"))

    def test_embedded_program_under_a_descendant_font_and_cmap(self):
        # Synthetic payloads exercise byte comparison only, without a font renderer.
        program = self.stream(b"font program A")
        cmap = self.stream(b"mapping A")
        desc = self.writer._add_object(mapping(FontFile2=program))
        child = self.writer._add_object(mapping(FontDescriptor=desc))
        font = mapping(Type=NameObject("/Font"), Subtype=NameObject("/Type0"),
                       DescendantFonts=ArrayObject([child]), ToUnicode=cmap)
        self.one[NameObject("/Resources")] = mapping(Font=mapping(F1=self.writer._add_object(font)))
        original = self.save("original.pdf")
        program.get_object().set_data(b"font program B")
        self.check_difference(original, self.save("program.pdf"), "page/1/Font/F1")
        program.get_object().set_data(b"font program A")
        cmap.get_object().set_data(b"mapping B")
        self.check_difference(original, self.save("mapping.pdf"), "page/1/Font/F1")

    def test_nested_form_payload_cannot_spoof_an_xref_entry(self):
        inner = self.stream(b"% comment\n999 0 obj\n0 0 1 1 re f\n", Subtype=NameObject("/Form"))
        outer = self.stream(b"/Im Do\n", Subtype=NameObject("/Form"), Resources=mapping(XObject=mapping(Im=inner)))
        self.one[NameObject("/Resources")] = mapping(XObject=mapping(Fm=outer))
        original = self.save("original.pdf")
        inner.get_object().set_data(b"% comment\n999 0 obj\n0 0 2 2 re f\n")
        report = self.check_difference(original, self.save("form.pdf"), "page/1/XObject/Fm")
        self.assertEqual(report["physical_objects"], [inner.idnum, inner.idnum])

    def test_same_content_in_different_storage_and_eof_padding(self):
        original = self.save("original.pdf")
        self.one.compress_content_streams()
        compressed = self.save("compressed.pdf")
        report = compare(original, compressed)
        self.assertFalse(report["byte_equal"])
        self.assertTrue(report["checked_semantics_equal"])
        suffix = self.base / "suffix.pdf"
        suffix.write_bytes(compressed.read_bytes() + b"\n")
        report = compare(compressed, suffix)
        self.assertEqual(report["first_byte_difference"], compressed.stat().st_size)
        self.assertEqual(report["physical_objects"], [None, None])
        self.assertTrue(report["checked_semantics_equal"])
        script = Path(__file__).resolve().parents[1] / "scripts/compare_pdf_editions.py"
        for args, expected in [([], 0), (["--require-byte-equal"], 1)]:
            with self.subTest(args=args):
                result = subprocess.run([sys.executable, str(script), str(compressed), str(suffix), *args],
                                        capture_output=True, text=True)
                self.assertEqual(result.returncode, expected, result.stderr)
                self.assertTrue(json.loads(result.stdout)["checked_semantics_equal"])
