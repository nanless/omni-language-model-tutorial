"""Compare two builds of ONE edition. Report byte and selected semantic differences separately.

Run: .venv/bin/python scripts/compare_pdf_editions.py original.pdf rebuilt.pdf
A match is limited to the dimensions, paint streams, links, bookmarks, embedded
font maps, tags and raster data inspected here. It is not PDF/UA certification.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from pypdf import PdfReader
from pypdf.generic import NullObject


def digest(value: bytes) -> str:
    return sha256(value).hexdigest()


def records(reader):
    """Use physical page numbers instead of writer-specific indirect object numbers."""
    numbers = {page.indirect_reference: i for i, page in enumerate(reader.pages, 1)}
    named = {str(k).lstrip("/"): v for k, v in reader.named_destinations.items()}

    def destination(value):
        value = value.get_object() if hasattr(value, "get_object") else value
        if not isinstance(value, list):
            value = named[str(value).lstrip("/")].dest_array
        return [numbers[value[0]], *[None if isinstance(x, NullObject) else str(x) for x in value[1:]]]

    def outline(tree, prefix):
        for i, item in enumerate(tree):
            key = f"{prefix}/{i}"
            if isinstance(item, list):
                yield from outline(item, key)
            else:
                yield key, [item.title, destination(item.dest_array)]

    yield from outline(reader.outline, "bookmark")
    for key in sorted(named):
        yield "anchor/" + key, destination(key)

    seen = set()

    def walk(node, path):
        value = node.get_object() if hasattr(node, "get_object") else node
        if isinstance(value, list):
            for i, child in enumerate(value):
                yield from walk(child, f"{path}/{i}")
        elif isinstance(value, dict):
            if id(value) in seen:
                raise ValueError(f"Duplicate or cyclic structure node at {path}")
            seen.add(id(value))
            yield path, [numbers.get(value.get("/Pg")), *[
                str(value.get(k, "")) for k in ("/S", "/T", "/Lang", "/Alt", "/ActualText", "/MCID")]]
            if "/K" in value:
                yield from walk(value["/K"], path + "/K")
        else:
            yield path, str(value)

    if "/StructTreeRoot" in reader.root_object:
        yield from walk(reader.root_object["/StructTreeRoot"]["/K"], "tags")
    fonts = {}
    for i, page in enumerate(reader.pages, 1):
        key = f"page/{i}"
        yield key + "/boxes", [list(page.mediabox), list(page.cropbox), page.rotation]
        for j, annot in enumerate(page.get("/Annots", [])):
            link = annot.get_object()
            action = link["/A"] if "/A" in link else {}
            dest = link.get("/Dest", action.get("/D"))
            yield f"{key}/annotation/{j}", [
                str(link.get("/Rect")), action.get("/URI"), destination(dest) if dest is not None else None]
        resources = page.get("/Resources", {})
        for name, ref in sorted(resources.get("/Font", {}).items()):
            font = ref.get_object()
            if "/ToUnicode" in font:
                if ref.idnum not in fonts:
                    fonts[ref.idnum] = digest(font["/ToUnicode"].get_data())
                yield f"{key}/font{name}", fonts[ref.idnum]
        for name, ref in sorted(resources.get("/XObject", {}).items()):
            obj = ref.get_object()
            if obj.get("/Subtype") == "/Image":
                color = obj["/ColorSpace"]
                palette = color[3].original_bytes if isinstance(color, list) and color[0] == "/Indexed" else b""
                yield f"{key}/image{name}", [obj["/Width"], obj["/Height"], digest(palette + obj.get_data())]
        contents = page.get_contents()
        yield key + "/paint", digest(contents.get_data() if contents is not None else b"")


def compare(first: Path, second: Path) -> dict:
    left, right = (digest(p.read_bytes()) for p in (first, second))
    result = {"byte_equal": left == right, "sha256": [left, right], "semantic_difference": None}
    if left != right:
        from itertools import zip_longest
        for a, b in zip_longest(records(PdfReader(first)), records(PdfReader(second))):
            if a != b:
                result["semantic_difference"] = {"first": a, "second": b}
                break
        with first.open("rb") as a, second.open("rb") as b:
            offset = 0
            while True:
                x, y = a.read(65536), b.read(65536)
                if x != y:
                    offset += next(i for i, pair in enumerate(zip_longest(x, y)) if pair[0] != pair[1])
                    break
                offset += len(x)
        result["first_byte_difference"] = offset
        # Object numbers here locate the physical streams, not logical identities.
        import re
        result["physical_objects"] = []
        for p in (first, second):
            prefix = p.read_bytes()[:offset + 1]
            objs = re.findall(rb"(?m)^(\d+) \d+ obj\b", prefix)
            result["physical_objects"].append(int(objs[-1]) if objs else None)
    result["checked_semantics_equal"] = result["semantic_difference"] is None
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("rebuilt", type=Path)
    args = parser.parse_args()
    report = compare(args.original, args.rebuilt)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    raise SystemExit(int(not report["checked_semantics_equal"]))
