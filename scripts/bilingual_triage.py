"""Route bilingual review prompts without promoting a lexical match to a signed-off translation.

The original warnings are retained, including both original locations. Candidate
realignments use anchors unique within a section and do not change the textbook.
"""
from __future__ import annotations

import argparse
from bisect import bisect_right
from collections import Counter
import csv
from difflib import SequenceMatcher
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from codes.chapters.ch00.io_contracts import strict_json_loads
from scripts.manifest_utils import authored_chapters, authored_research, is_v3_or_v4_active
from scripts.review_bilingual import compare, inventory, normalize, review_inventories, traits

READINGS = ROOT / "reports/bilingual_readings.json"
DIRECTION = {"iff", "only_if", "sign", "unit", "inequality", "upper_bound", "lower_bound",
             "positive", "negative", "ordered_quantities", "ordered_relations"}
SUPERSCRIPT = re.compile(r"(?<=\d)[⁺⁻]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+")
ANCHOR = re.compile(r"E\d\d-\d\d|[0-9]+(?:\.[0-9]+)?")
SUBJECT = re.compile(r"(?<![A-Za-z])([A-Za-z](?:_\w+)?)\s*(<=|>=|<|>|≠|=)\s*([+-]?\d+(?:\.\d+)?)")
UNIT_NAMES = {"second": "s", "millisecond": "ms", "microsecond": "μs",
              "kilohertz": "kHz", "hertz": "Hz", "decibel": "dB", "bit": "bit"}
ENGLISH_UNITS = re.compile(r"(?<=\d)[\s-]*(" + "|".join(UNIT_NAMES) + r")s?\b", re.I)


def clean(text):
    """Retain signs, comparison operators and units, excluding Markdown destinations."""
    text = re.sub(r"!?\[(.*?)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"^\s*(?:>\s+)*(?:(?:[-*]|\d+\.)\s+)?", "", text)
    text = SUPERSCRIPT.sub(lambda m: "^{" + m[0] + "}", text)
    text = re.sub(r"\b(?:exactly when|necessary and sufficient)\b|充要条件", " iff ", text, flags=re.I)
    # Expand the multi-character units before the generic 秒 replacement.
    text = text.replace("微秒", "μs").replace("秒钟", "秒")
    text = ENGLISH_UNITS.sub(lambda m: " " + UNIT_NAMES[m[1].lower()], text)
    text = normalize(text).replace(r"\lt ", "<").replace(r"\gt ", ">")
    # Standardize x-1 and x - 1, preserving the sign on a literal such as x=-1.
    text = re.sub(r"(?<=[A-Za-z0-9])\s*-\s*(?=\d)", " - ", text)
    return re.sub(r"(?<=\d)\.(\d*?[1-9])0+(?!\d)", r".\1", text)


def extra_flags(left, right):
    """Detect swaps hidden by equal bags of signs, values or operators."""
    flags = []
    inputs = (left, right)
    groups = [traits(text)[1] for text in inputs]
    sequences = [tuple((s.lstrip("+"), n, u) for s, n, u in group) for group in groups]
    if sequences[0] != sequences[1] and Counter(sequences[0]) == Counter(sequences[1]):
        flags.append("ordered_quantities")
    relations = [SUBJECT.findall(text) for text in inputs]
    if relations[0] and relations[1] and Counter(relations[0]) != Counter(relations[1]):
        if Counter(a for a, _, _ in relations[0]) == Counter(a for a, _, _ in relations[1]):
            flags.append("ordered_relations")
    return flags


def fingerprint(zh, en):
    return sha256((zh + "\0" + en).encode("utf-8")).hexdigest()


def anchors(lines):
    """Use ordered numbers and exercise IDs within one section."""
    return [tuple(ANCHOR.findall(re.sub(r"(E\d\d) - (\d\d)", r"\1-\2", text))) for _, text in lines]


def realign(left, right):
    """Suggest one-to-one paragraph links. Never equate two empty signatures."""
    z, e = anchors(left), anchors(right)
    z_count, e_count = Counter(z), Counter(e)
    unique = {k for k in z_count.keys() & e_count.keys()
              if z_count[k] == e_count[k] == 1 and (len(k) >= 2 or (k and k[0].startswith("E")))}
    # Keep only matching blocks that preserve reading order.
    a = [(i, key) for i, key in enumerate(z) if key in unique]
    b = [(i, key) for i, key in enumerate(e) if key in unique]
    matcher = SequenceMatcher(None, [k for _, k in a], [k for _, k in b], autojunk=False)
    pairs = {}
    for first, second, length in matcher.get_matching_blocks():
        for offset in range(length):
            pairs[left[a[first + offset][0]][0]] = right[b[second + offset][0]][0]
    return pairs


def route(adjusted, moved=False):
    if "unpaired" in adjusted:
        return "unpaired"
    if DIRECTION.intersection(adjusted):
        return "direction"
    if {"exception", "assumption"}.intersection(adjusted):
        return "condition"
    if adjusted:
        return "numbers"
    return "realigned" if moved else "format"


def _line(ref):
    return int(ref.rsplit(":", 1)[1]) if ref else None


def read_pair(paths, sources, readings, *, legacy_markers=False, v3_live_mode=False):
    """Preserve every original cue. Additional order checks have a separate count."""
    zh = paths[0]
    editions = tuple(inventory(source, legacy_markers=legacy_markers) for source in sources)
    rows, errors = review_inventories(paths, editions)
    sections = [r for r in rows if r["kind"] in {"intro", "section"}]
    if errors:
        raise ValueError(errors[:5])
    limits = [[0] + [n for n, _ in data[0]] for data in editions]
    notes = readings["sections"].get(zh) if v3_live_mode else readings["sections"][zh]
    if not v3_live_mode and len(sections) - 1 != len(notes):
        raise ValueError(f"{zh}: review section count changed")
    queue, additions = [], []
    tables, displays = [], []
    explanations = readings["display_differences"].get(zh, [])
    reviewed = {entry["sha256"]: entry["reading"] for entry in explanations}
    if len(reviewed) != len(explanations):
        raise ValueError(f"Duplicate display notes in {zh}")

    def mark(section, kind, zn, en_n, flags, adjusted, proposed=None, reading=None):
        moved = proposed is not None and proposed != (zn, en_n)
        category = "display_note" if reading else route(adjusted, moved)
        record = dict(section=section, kind=kind, zh=zn, en=en_n, flags=flags,
                      adjusted=adjusted, route=category)
        if moved:
            record["suggested"] = list(proposed)
        if reading:
            record["reading"] = reading
        (queue if flags else additions).append(record)

    for i, row in enumerate(sections):
        if i:
            if not v3_live_mode:
                note = notes[i - 1]
                if row["titles"] != [note["zh"], note["en"]] or not note["claim"] or not note["boundary"]:
                    raise ValueError(f"{zh}: review section identity changed at {row['zh']}")
                row.update(claim=note["claim"], boundary=note["boundary"])
            elif isinstance(notes, list) and i - 1 < len(notes) and row["titles"] == [notes[i - 1].get("zh"), notes[i - 1].get("en")]:
                note = notes[i - 1]
                row.update(claim=note.get("claim", ""), boundary=note.get("boundary", ""))
            else:
                row.update(claim="v3-live-section", boundary="v3-bilingual-parity")
        chunks = []
        for inv, bounds in zip(editions, limits):
            stop = bounds[i + 1] if i + 1 < len(bounds) else sys.maxsize
            chunks.append({n: clean(t) for n, t in inv[3] if bounds[i] < n < stop})
        z_lines, e_lines = chunks
        forward = realign(list(z_lines.items()), list(e_lines.items()))
        backward = {e: z for z, e in forward.items()}
        checks = row.pop("checks")
        for z, e, flags in checks:
            proposed = (z, e)
            if z in forward:
                proposed = (z, forward[z])
            elif e in backward:
                proposed = (backward[e], e)
            if None in proposed:
                adjusted = ["unpaired"]
            else:
                left, right = z_lines[proposed[0]], e_lines[proposed[1]]
                adjusted = compare(left, right) + extra_flags(left, right)
            mark(i, "paragraph", z, e, flags, adjusted, proposed)
        # Equal numeric multisets can still hide a swap in previously silent pairs.
        flagged = {z for z, _, _ in checks}
        for (z, left), (e, right) in zip(z_lines.items(), e_lines.items()):
            if z not in flagged and forward.get(z, e) == e and backward.get(e, z) == z:
                if not compare(left, right) and (extra := extra_flags(left, right)):
                    mark(i, "paragraph", z, e, [], extra)
    for row in rows:
        if row["kind"] not in ("table", "equation"):
            continue
        z, e = _line(row["zh"]), _line(row["en"])
        i = bisect_right(limits[0], z) - 1
        if bisect_right(limits[1], e) - 1 != i:
            raise ValueError(f"Different section for {row['zh']} and {row['en']}")
        if row["kind"] == "equation":
            a, b = [inv[1][len(displays)][2] for inv in editions]
            # Stripping spaces can fuse a control word and a variable, e.g. \sin x vs. \sinx.
            if row["same_tex"] and re.findall(r"\\[A-Za-z]+", a) != re.findall(r"\\[A-Za-z]+", b):
                raise ValueError(f"Different TeX control words at {row['zh']} and {row['en']}")
            if not row["same_tex"]:
                key = fingerprint(a, b)
                if not reviewed.get(key):
                    if not v3_live_mode:
                        raise ValueError(f"Review changed display at {row['zh']} and {row['en']}: {key}")
                    row["reading"] = "v3-localized-display"
                else:
                    row["reading"] = reviewed.pop(key)
                if row["flags"]:
                    mark(i, "equation", z, e, row["flags"], [], reading=row["reading"])
            displays.append(dict(section=i, **row))
        else:
            a, b = [inv[2][len(tables)][1] for inv in editions]
            for offset, flags in row["checks"]:
                line_offset = offset + int(offset > 0)
                if offset >= min(len(a), len(b)):
                    adjusted = ["unpaired"]
                else:
                    left, right = clean(a[offset]), clean(b[offset])
                    adjusted = compare(left, right) + extra_flags(left, right)
                mark(i, "table", z + line_offset if offset < len(a) else None,
                     e + line_offset if offset < len(b) else None, flags, adjusted)
            flagged = {j for j, _ in row.pop("checks")}
            for j, (left, right) in enumerate(zip(a, b)):
                if j not in flagged and (extra := extra_flags(clean(left), clean(right))):
                    ofs = j + int(j > 0)
                    mark(i, "table", z + ofs, e + ofs, [], extra)
            tables.append(dict(section=i, **row))
    if reviewed and not v3_live_mode:
        raise ValueError(f"Stale display notes in {zh}: {list(reviewed)}")
    for i, section in enumerate(sections):
        section["routes"] = dict(Counter(q["route"] for q in queue if q["section"] == i))
        section["additional"] = sum(q["section"] == i for q in additions)
    return dict(paths=list(paths), pair_sha256=fingerprint(*sources),
                sections=sections, displays=displays, tables=tables,
                original=queue, additional=additions)


def audit(root, readings, *, legacy_markers=False):
    books = []
    manifest = strict_json_loads((root / "scripts/book_manifest.json").read_bytes())
    v3_live_mode = is_v3_or_v4_active(manifest)
    for folder, items in (("chapters", authored_chapters(manifest)),
                          ("codes/chapters/ch00/research", authored_research(manifest))):
        for entry in items:
            paths = [f"{folder}{suffix}/{entry['file']}" for suffix in ("", "_en")]
            sources = [(root / path).read_text(encoding="utf-8") for path in paths]
            books.append(read_pair(paths, sources, readings, legacy_markers=legacy_markers, v3_live_mode=v3_live_mode))
    docs = {book["paths"][0] for book in books}
    if not v3_live_mode and (docs != set(readings["sections"]) or set(readings["display_differences"]) - docs):
        raise ValueError("Unmapped reading notes")
    counts = {field: sum(len(b[field]) for b in books)
              for field in ("sections", "displays", "tables", "original", "additional")}
    counts["sections"] -= len(books)  # One untitled preamble per document.
    counts["tagged"] = sum(bool(r["tag"]) for b in books for r in b["displays"])
    counts["different_tex"] = sum(not r["same_tex"] for b in books for r in b["displays"])
    routes = Counter(q["route"] for b in books for q in b["original"])
    return {"counts": counts, "original_routes": dict(routes), "documents": books}


def export_queue(result, target):
    """Persist the two queues with source paths and any suggested location kept separate."""
    with target.open("w", encoding="utf-8-sig", newline="") as dest:
        writer = csv.writer(dest, delimiter="\t", lineterminator="\n")
        writer.writerow(["queue", "kind", "route", "zh", "en", "original flags", "adjusted flags",
                         "suggested zh", "suggested en", "section", "claim", "boundary", "display reading"])
        for doc in result["documents"]:
            def locations(z, e):
                return [f"{path}:{n}" if n else "" for path, n in zip(doc["paths"], (z, e))]
            for queue in ("original", "additional"):
                for case in doc[queue]:
                    section = doc["sections"][case["section"]]
                    writer.writerow([queue, case["kind"], case["route"], *locations(case["zh"], case["en"]),
                                     ",".join(case["flags"]), ",".join(case["adjusted"]),
                                     *locations(*case.get("suggested", (None, None))), section["titles"][0],
                                     section.get("claim", ""), section.get("boundary", ""), case.get("reading", "")])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Validate bilingual readings and alignment without writing files.")
    parser.add_argument("--root", type=Path, default=ROOT, help="Alternative tree with the same chapter inventory.")
    parser.add_argument("--legacy-markers", action="store_true",
                        help="Replay the pre-fix list marker parser for historical queue counts.")
    parser.add_argument("--json", action="store_true", help="Output all sections and source locations.")
    parser.add_argument("--tsv", type=Path, help="Write both queues for a side-by-side review.")
    args = parser.parse_args()
    readings = strict_json_loads(READINGS.read_bytes())
    result = audit(args.root, readings, legacy_markers=args.legacy_markers)
    if args.tsv:
        export_queue(result, args.tsv)
    if not args.json:
        del result["documents"]
    print(json.dumps(result, ensure_ascii=False, indent=None if args.json else 2))


if __name__ == "__main__":
    main()
