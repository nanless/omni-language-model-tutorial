"""Compare two builds of ONE edition, separating bytes from selected reading checks.

Run: .venv/bin/python scripts/compare_pdf_editions.py original.pdf rebuilt.pdf
A match is limited to the page, navigation, tag and resource records inspected
here. This diagnostic for the book's generated PDFs does not certify PDF/UA.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
from itertools import zip_longest
import json
from pathlib import Path

from pypdf import PdfReader
from pypdf.generic import IndirectObject, NullObject, StreamObject


def _binary_diff(first, second):
    """Read each input once to obtain its digest, size and first differing byte."""
    hashes, sizes = [sha256(), sha256()], [0, 0]
    offset = None
    while True:
        left, right = first.read(65536), second.read(65536)
        if not left and not right:
            break
        if offset is None and left != right:
            offset = sizes[0] + next(i for i, (x, y) in enumerate(zip_longest(left, right)) if x != y)
        for i, chunk in enumerate((left, right)):
            hashes[i].update(chunk)
            sizes[i] += len(chunk)
    return offset, sizes, [h.hexdigest() for h in hashes]


def _physical(reader, size, offset):
    """Locate a top-level object from actual xref offsets, never stream contents."""
    if offset >= size:
        return {"kind": "end-of-file"}, None
    # pypdf 6.21+ exposes uncompressed object offsets grouped by generation.
    offsets = sorted((pos, num, gen) for gen, entries in reader.xref.items()
                     for num, pos in entries.items() if num and pos > 0)
    previous = None
    stop = size
    for pos, num, gen in offsets:
        if pos > offset:
            stop = pos
            break
        previous = pos, num, gen
    if previous is None:
        return {"kind": "header"}, None
    pos, num, gen = previous
    xref = reader._startxref
    if pos < xref <= offset:
        return {"kind": "cross-reference table or trailer"}, None
    if pos < xref < stop:
        stop = xref
    # Our writer puts endobj immediately before the next object or xref.
    # A trailing newline or an appended EOF suffix is outside the object.
    tail = max(pos, stop - 128)
    reader.stream.seek(tail)
    end = reader.stream.read(stop - tail).rfind(b"endobj")
    if end >= 0 and offset >= tail + end + len(b"endobj"):
        return {"kind": "separator or trailer"}, None
    obj = reader.get_object(IndirectObject(num, gen, reader))
    result = {"object": num, "generation": gen, "start": pos, "kind": type(obj).__name__}
    if isinstance(obj, dict):
        result["kind"] = str(obj.get("/Type", result["kind"]))
        if "/Subtype" in obj:
            result["subtype"] = str(obj["/Subtype"])
    if isinstance(obj, StreamObject):
        result["decoded_sha256"] = sha256(obj.get_data()).hexdigest()
    return result, obj


def _members(stream):
    """Yield member numbers and hashes in a packed object stream, without expanding references."""
    data = stream.get_data()
    first, count = int(stream["/First"]), int(stream["/N"])
    header = list(map(int, data[:first].split()))
    if len(header) != 2 * count:
        raise ValueError("Malformed object stream header")
    offsets = [first + value for value in header[1::2]] + [len(data)]
    for number, start, end in zip(header[::2], offsets, offsets[1:]):
        if not first <= start < end <= len(data):
            raise ValueError("Malformed object stream offsets")
        yield {"object": number, "sha256": sha256(data[start:end]).hexdigest()}


def _resolve(obj):
    return obj.get_object() if isinstance(obj, IndirectObject) else obj


def _resource_hash():
    """Hash decoded streams and their dictionaries, including embedded and nested resources."""
    cache = {}
    active = set()

    def fingerprint(value):
        if isinstance(value, IndirectObject):
            if value in active:
                raise ValueError("Cyclic PDF resource graph")
            if value not in cache:
                active.add(value)
                cache[value] = fingerprint(value.get_object())
                active.remove(value)
            return cache[value]
        # Tag each type, with fixed-size child hashes to keep boundaries unambiguous.
        h = sha256()
        if isinstance(value, dict):
            stream = isinstance(value, StreamObject)
            h.update(b"stream" if stream else b"dict")
            for name, child in sorted(value.items()):
                if stream and name in ("/Length", "/Filter", "/DecodeParms"):
                    continue
                h.update(fingerprint(name))
                h.update(fingerprint(child))
            if stream:
                h.update(sha256(value.get_data()).digest())
        elif isinstance(value, list):
            h.update(b"array")
            for child in value:
                h.update(fingerprint(child))
        else:
            h.update(type(value).__name__.encode("ascii") + b"\0")
            h.update(value if isinstance(value, bytes) else str(value).encode("utf-8"))
        return h.digest()

    return lambda obj: fingerprint(obj).hex()


def records(reader):
    """Use physical page numbers and tree paths instead of writer-specific object numbers."""
    pages = list(reader.pages)
    numbers = {page.indirect_reference: i for i, page in enumerate(pages, 1)}
    named = {str(k).removeprefix("/"): v for k, v in reader.named_destinations.items()}
    fingerprint = _resource_hash()

    def destination(value, action_type: str = ""):
        value = _resolve(value)
        if action_type not in ("", "/GoTo"):
            if isinstance(value, list):
                return [None if isinstance(x, NullObject) else str(_resolve(x)) for x in value]
            return str(value)
        if not isinstance(value, list):
            value = named[str(value).removeprefix("/")].dest_array
        return [numbers[value[0]], *[None if isinstance(x, NullObject) else str(_resolve(x)) for x in value[1:]]]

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

    catalog = reader.root_object
    yield "document/language", str(_resolve(catalog.get("/Lang", "")))
    if "/StructTreeRoot" in catalog:
        annotations = {ref: (i, j) for i, page in enumerate(pages, 1)
                       for j, ref in enumerate(_resolve(page.get("/Annots", [])))
                       if isinstance(ref, IndirectObject)}
        tree = catalog["/StructTreeRoot"]
        yield "tags/roles", fingerprint(tree.get("/RoleMap", {}))
        owners = {id(tree): "tags"}

        def walk(node, path):
            value = _resolve(node)
            if isinstance(value, list):
                for i, child in enumerate(value):
                    yield from walk(child, f"{path}/{i}")
            elif isinstance(value, dict):
                if id(value) in owners:
                    raise ValueError(f"Duplicate or cyclic structure node at {path}")
                owners[id(value)] = path
                entry = {k: str(_resolve(value[k])) for k in
                         ("/Type", "/S", "/T", "/Lang", "/Alt", "/ActualText", "/E", "/MCID") if k in value}
                if "/Pg" in value:
                    entry["/Pg"] = numbers[value.raw_get("/Pg")]
                if "/P" in value:
                    entry["/P"] = owners.get(id(value["/P"]), "unresolved parent")
                if "/Obj" in value:
                    entry["/Obj"] = annotations[value.raw_get("/Obj")]
                if "/A" in value:
                    entry["/A"] = fingerprint(value.get("/A"))
                yield path, entry
                if "/K" in value:
                    yield from walk(value["/K"], path + "/K")
            else:
                yield path, str(value)

        yield from walk(tree.get("/K", []), "tags/K")

        seen_tree = set()

        def parent_records(node):
            node = _resolve(node)
            if id(node) in seen_tree:
                raise ValueError("Duplicate or cyclic parent number tree node")
            seen_tree.add(id(node))
            for child in _resolve(node.get("/Kids", [])):
                yield from parent_records(child)
            nums = _resolve(node.get("/Nums", []))
            for i in range(0, len(nums), 2):
                targets = _resolve(nums[i + 1])
                targets = targets if isinstance(targets, list) else [targets]
                paths = [None if isinstance(obj, NullObject) else owners[id(obj)]
                         for obj in map(_resolve, targets)]
                yield f"parent-tree/{nums[i]}", paths

        if "/ParentTree" in tree:
            yield from parent_records(tree["/ParentTree"])

    for i, page in enumerate(pages, 1):
        key = f"page/{i}"
        yield key + "/boxes", [list(page.mediabox), list(page.cropbox), page.rotation, float(page.user_unit)]
        yield key + "/reading", [str(page.get(k, "")) for k in ("/Tabs", "/StructParents", "/Lang")]
        for j, annot in enumerate(_resolve(page.get("/Annots", []))):
            link = _resolve(annot)
            action = link["/A"] if "/A" in link else {}
            action_type = "" if "/Dest" in link else str(_resolve(action.get("/S", "")))
            dest = link.get("/Dest", action.get("/D"))
            yield f"{key}/annotation/{j}", [
                str(link.get("/Subtype")), str(_resolve(link.get("/Rect"))), str(link.get("/F", "")),
                str(_resolve(link.get("/Contents", ""))), str(link.get("/StructParent", "")),
                str(action.get("/S", "")), str(_resolve(action.get("/URI", ""))),
                destination(dest, action_type) if dest is not None else None]
        resources = _resolve(page.get("/Resources", {}))
        for kind in ("/Font", "/XObject", "/ExtGState"):
            for name, ref in sorted(_resolve(resources.get(kind, {})).items()):
                yield key + kind + name, fingerprint(ref)
        contents = page.get_contents()
        yield key + "/paint", sha256(contents.get_data() if contents is not None else b"").hexdigest()


def compare(first: Path, second: Path) -> dict:
    with first.open("rb") as a, second.open("rb") as b:
        offset, sizes, hashes = _binary_diff(a, b)
        result = {"byte_equal": offset is None, "sha256": hashes, "sizes": sizes, "semantic_difference": None}
        if offset is not None:
            readers = PdfReader(a), PdfReader(b)
            details, objects = zip(*(_physical(reader, size, offset) for reader, size in zip(readers, sizes)))
            result.update(first_byte_difference=offset, physical_details=details,
                          physical_objects=[item.get("object") for item in details])
            if all("decoded_sha256" in item for item in details):
                result["physical_stream_data_equal"] = details[0]["decoded_sha256"] == details[1]["decoded_sha256"]
            if all(item["kind"] == "/ObjStm" for item in details):
                for x, y in zip_longest(*map(_members, objects)):
                    if x != y:
                        result["packed_member_difference"] = {"first": x, "second": y}
                        break
            for x, y in zip_longest(*map(records, readers)):
                if x != y:
                    parts = (x or y)[0].split("/")
                    category = parts[2] if parts[0] == "page" else parts[0]
                    result["semantic_difference"] = {"category": category, "first": x, "second": y}
                    break
    result["checked_semantics_equal"] = result["semantic_difference"] is None
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("rebuilt", type=Path)
    parser.add_argument("--require-byte-equal", action="store_true", help="Also fail on serialization-only drift.")
    args = parser.parse_args()
    report = compare(args.original, args.rebuilt)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    raise SystemExit(int(not report["byte_equal" if args.require_byte_equal else "checked_semantics_equal"]))
