"""Synchronize GitHub-visible anchors immediately before numbered chapter and handbook headings."""
from __future__ import annotations

import argparse
from bisect import bisect_right
from collections import Counter
from pathlib import Path
import re

if __package__:
    from .build_markdown_helpers import code_block_ranges, without_chapter_anchors
else:
    from build_markdown_helpers import code_block_ranges, without_chapter_anchors

ROOT = Path(__file__).resolve().parents[1]
# Only these exact reserved forms are managed; exercise and custom anchors survive.
NUMBERED = re.compile(r'^#{1,4}[ \t]+(\d+[a-z]?(?:\.\d+)+)(?=[ \t]|\r?$)', re.M)
HB_NUMBERED = re.compile(r'^#{2,4}[ \t]+(\d+(?:\.\d+)*)(?:\.(?=[ \t])|(?=[ \t]|\r?$))', re.M)
_CHAPTER_MANAGED_ANCHOR = re.compile(r'^<a name="sec-\d+[a-z]?(?:-\d+)+"></a>\r?\n(?:\r?\n)?', re.M)
_ALNUM_CHAPTER_ANCHOR = re.compile(r'^<a name="sec-\d+[a-z](?:-\d+)+"></a>\r?\n(?:\r?\n)?', re.M)
HB_FOLDERS = ("codes/chapters/ch00/research", "codes/chapters/ch00/research_en")


def outside_code(pattern, text):
    ranges = sorted(code_block_ranges(text))
    starts = [a for a, _ in ranges]
    # Nested raw-code and fenced ranges may overlap.
    ends = []
    for _, end in ranges:
        ends.append(max(ends[-1], end) if ends else end)
    for match in pattern.finditer(text):
        index = bisect_right(starts, match.start()) - 1
        if index < 0 or match.start() >= ends[index]:
            yield match


def _strip_managed_anchors(text, *, include_single: bool = False):
    if include_single:
        text = without_chapter_anchors(text)
    if '<a name="sec-' not in text:
        return text
    pattern = _ALNUM_CHAPTER_ANCHOR if include_single else _CHAPTER_MANAGED_ANCHOR
    out = []
    offset = 0
    for match in outside_code(pattern, text):
        out.append(text[offset:match.start()])
        offset = match.end()
    out.append(text[offset:])
    return "".join(out)


def synchronized(text, *, pattern=NUMBERED, include_single: bool | None = None):
    if include_single is None:
        include_single = pattern is HB_NUMBERED
    text = _strip_managed_anchors(text, include_single=include_single)
    seen = Counter()
    result = []
    offset = 0
    eol = "\r\n" if "\r\n" in text else "\n"
    for match in outside_code(pattern, text):
        base = "sec-" + match[1].replace(".", "-")
        seen[base] += 1
        anchor = base if seen[base] == 1 else f"{base}-{seen[base]}"
        result.extend((text[offset:match.start()], f'<a name="{anchor}"></a>{eol}{eol}'))
        offset = match.start()
    result.append(text[offset:])
    return "".join(result)


def _iter_targets():
    for folder in ("chapters", "chapters_en"):
        for path in sorted((ROOT / folder).glob("*.md")):
            yield path, NUMBERED, False
    for folder in HB_FOLDERS:
        for path in sorted((ROOT / folder).glob("*.md")):
            if path.name == "README.md":
                continue
            yield path, HB_NUMBERED, True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    changed = []
    for path, pattern, include_single in _iter_targets():
        original = path.read_bytes().decode("utf-8")
        updated = synchronized(original, pattern=pattern, include_single=include_single)
        if updated != original:
            changed.append(str(path.relative_to(ROOT)))
            if args.write:
                path.write_bytes(updated.encode("utf-8"))
    if changed:
        print(("Updated " if args.write else "Run scripts/chapter_anchors.py --write for ") + ", ".join(changed))
    return int(bool(changed) and args.check)


if __name__ == "__main__":
    raise SystemExit(main())
