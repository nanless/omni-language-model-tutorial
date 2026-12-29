"""Locate paired sections, statements, displays and tables for editorial review.

Run with --json to retain every location. Lexical warnings are reading prompts,
not translation verdicts. --strict additionally fails on lexical warnings.
"""
from __future__ import annotations

import argparse
from collections import Counter
from functools import lru_cache
import itertools
import json
from pathlib import Path
import re
import sys
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_markdown_helpers import INLINE_CODE_RE, code_block_ranges
from scripts.manifest_utils import authored_chapters, authored_research

# Keep the direction of implications and inequalities. Do not fold them into
# a single generic "condition" marker.
CUES = {
    "iff": r"当且仅当|\bif and only if\b|\biff\b",
    "only_if": r"仅当|只有|\bonly (?:if|when)\b",
    "assumption": r"假设|假定|设定|若|前提|\b(?:if|assum\w+|suppose|given|provided)\b",
    "exception": r"除非|例外|失效|不成立|局限|\b(?:unless|except\w*|fail\w*|limitation\w*)\b",
    "lower_bound": r"下界|下限|至少|不小于|\b(?:lower bound|at least|no less than|minimum)\b",
    "upper_bound": r"上界|上限|至多|不超过|\b(?:upper bound|at most|no more than|maximum)\b",
    "positive": r"正数|为正|正值|\bpositive\b",
    "negative": r"负数|为负|负值|\bnegative\b",
}
PATTERNS = {name: re.compile(pat, re.I) for name, pat in CUES.items()}
NUMBER = re.compile(r"(?<![\dA-Za-z])([+\-]?)\s*(\d+(?:\.\d+)?)\s*(kHz|Hz|ms|μs|s|dB|kbps|bps|MiB|GiB|MB|GB|%|bits?|nats?)?(?![\dA-Za-z])")
SEPARATOR = re.compile(r"^\s*(?:>\s*)*\|?\s*:?-+:?\s*(?:\|\s*:?-+:?\s*)+\|?\s*$")
DISPLAY = re.compile(r"(?<!\\)\$\$(.+?)(?<!\\)\$\$", re.S)
INLINE = re.compile(r"(?<![\\$])\$(?!\$)(.+?)(?<!\\)\$(?!\$)")
FIGURE = re.compile(r"!\[(?:图|Fig(?:ure)?\.?)\s*(\d+b?)(?![0-9b–—-])(?![^\]]*?-[Ss][Vv][Gg]).*?\]\([^)]*/fig(\d+b?)_")


def normalize(text):
    text = unicodedata.normalize("NFKC", text).replace("−", "-").replace("{,}", ",")
    text = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text)
    text = re.sub(r"\\(?:mathrm|text|mathbf)\{([^{}]*)\}", r"\1", text)
    text = re.sub(r"\\(?:[,;! ]|quad\b)", " ", text).replace(r"\%", "%")
    for a, b in (("毫秒", "ms"), ("秒", "s"), ("千赫兹", "kHz"), ("赫兹", "Hz"),
                 ("分贝", "dB"), ("比特", "bit"), ("≥", ">="), ("≤", "<="),
                 (r"\geq", ">="), (r"\leq", "<=")):
        text = text.replace(a, b)
    text = re.sub(r"(?<=\d)\.0+\b", "", text)
    text = re.sub(r"(?<=\d)\.0+(?=[a-zA-Z])", "", text)
    return re.sub(r"\\(le|ge)\b", lambda m: "<=" if m[1] == "le" else ">=", text)


@lru_cache(maxsize=4096)
def traits(text):
    text = normalize(text)
    cues = [key for key, pattern in PATTERNS.items() if pattern.search(text)]
    if "iff" in cues:
        cues = [key for key in cues if key not in ("only_if", "assumption")]
    elif "only_if" in cues:
        cues = [key for key in cues if key != "assumption"]
    values = [(sign, num, unit.rstrip("s") if unit in {"bits", "nats"} else unit)
              for sign, num, unit in NUMBER.findall(text)]
    return tuple(cues), tuple(values), tuple(re.findall(r"<=|>=|<|>|≠", text))


def compare(zh, en):
    left, right = traits(zh), traits(en)
    flags = []
    for key in ("iff", "only_if", "assumption", "exception", "upper_bound", "lower_bound", "positive", "negative"):
        if (key in left[0]) != (key in right[0]):
            flags.append(key)
    if Counter(left[2]) != Counter(right[2]):
        flags.append("inequality")
    for label, index in (("sign", 0), ("unit", 2)):
        def grouped(values):
            # Explicit + and an unsigned number both denote positive magnitudes.
            return Counter((v[1], v[index].replace("+", "")) for v in values)
        if grouped(left[1]) != grouped(right[1]) and Counter(v[1] for v in left[1]) == Counter(v[1] for v in right[1]):
            flags.append(label)
    if Counter(v[1] for v in left[1]) != Counter(v[1] for v in right[1]):
        flags.append("numbers")
    return flags


def _mask(value):
    return re.sub(r"[^\n]", " ", value)


def inventory(source, *, legacy_markers=False):
    pieces = list(source)
    for a, b in code_block_ranges(source):
        pieces[a:b] = _mask(source[a:b])
    raw = "".join(pieces)
    math_text = INLINE_CODE_RE.sub(lambda m: _mask(m[0]), raw)
    displays = []
    for match in DISPLAY.finditer(math_text):
        tag = re.search(r"\\tag\{((?:0[a-c]?|[1-9]\d*|[ABC]|S\d+|H\d+)-\d+[a-z]?)\}", match[1])
        displays.append((math_text.count("\n", 0, match.start()) + 1, tag[1] if tag else "", match[1]))
        pieces[match.start():match.end()] = _mask(match[0])
    visible = "".join(pieces)
    lines = visible.splitlines()
    headings = [(i, line[3:]) for i, line in enumerate(lines, 1) if line.startswith("## ")]
    tables, table_lines = [], set()
    for i, line in enumerate(lines):
        if i and SEPARATOR.match(line) and "|" in lines[i - 1]:
            end = i + 1
            while end < len(lines) and re.match(r"^\s*(?:>\s*)*\|", lines[end]):
                end += 1
            tables.append((i, [lines[i - 1]] + lines[i + 1:end]))
            table_lines.update(range(i, end + 1))
    paragraphs, figures = [], []
    for line_no, line in enumerate(lines, 1):
        if not line.strip() or line.startswith(("#", "<")) or line_no in table_lines:
            continue
        figures.extend((line_no, label, filename) for label, filename in FIGURE.findall(line))
        value = re.sub(r"!?\[(.*?)\]\([^)]*\)", r"\1", line)
        # A negative literal or decimal at the start of a line is not a list.
        # The historical pattern is used only to replay the earlier review queue.
        marker = (r"^\s*(?:>\s*)*(?:[-*]|\d+\.)?\s*" if legacy_markers
                  else r"^\s*(?:>\s+)*(?:(?:[-*]|\d+\.)\s+)?")
        value = re.sub(marker, "", value)
        if value and value != "---":
            paragraphs.append((line_no, value))
    return headings, displays, tables, paragraphs, figures


def _loc(path, row):
    return f"{path}:{max(1, row[0])}" if row else None


def _paired(left, right):
    return itertools.zip_longest(left, right)


def review_pair(zh_path, en_path, zh, en):
    return review_inventories((zh_path, en_path), (inventory(zh), inventory(en)))


def review_inventories(paths, editions):
    """Reuse the markdown inventories when following a warning back to its source."""
    zh_path, en_path = paths
    rows, errors = [], []
    for path, inv in zip(paths, editions):
        for line, label, actual in inv[-1]:
            if label.lstrip("0") != actual.lstrip("0"):
                errors.append(f"{path}:{line} figure {label} links to {actual}")

    def pair_record(kind, a, b):
        record = {"kind": kind, "zh": _loc(zh_path, a), "en": _loc(en_path, b)}
        if not a or not b:
            errors.append(f"Unpaired {kind}: {record}")
        rows.append(record)
        return record

    for a, b in _paired(editions[0][1], editions[1][1]):
        row = pair_record("equation", a, b)
        row["tag"] = (a or b)[1]
        if a and b:
            if a[1] != b[1]:
                errors.append(f"Tag mismatch {a[1]}/{b[1]} at {row['zh']}")
            row["same_tex"] = re.sub(r"\s+", "", a[2]) == re.sub(r"\s+", "", b[2])
            row["flags"] = [] if row["same_tex"] else compare(a[2], b[2])
    for a, b in _paired(editions[0][2], editions[1][2]):
        row = pair_record("table", a, b)
        if a and b:
            row["rows"] = [len(a[1]), len(b[1])]
            row["checks"] = [(i, flags) for i, (z, e) in enumerate(_paired(a[1], b[1]))
                             if (flags := compare(z, e) if z and e else ["unpaired"])]
    sections = [[(0, "")] + inv[0] for inv in editions]
    for i, (a, b) in enumerate(_paired(*sections)):
        if not a or not b:
            pair_record("section", a, b)
            continue
        row = pair_record("section" if i else "intro", a, b)
        row["titles"] = [a[1], b[1]]
        groups = []
        for headings, inv in zip(sections, editions):
            start = headings[i][0]
            stop = headings[i + 1][0] if i + 1 < len(headings) else sys.maxsize
            groups.append([(n, s) for n, s in inv[3] if start < n < stop])
        row["evidence"] = []
        for group in groups:
            first, cues, units = {}, {}, {}
            for line, value in group:
                labels, numbers, _ = traits(value)
                for label in labels:
                    cues.setdefault(label, line)
                for _, _, unit in numbers:
                    if unit:
                        units.setdefault(unit, line)
                for expr in INLINE.findall(value):
                    first.setdefault(expr, line)
            row["evidence"].append({"paragraphs": len(group), "first_math": first,
                                    "conditions": cues, "units": units,
                                    "footnotes": [n for n, v in group if "[^" in v]})
        # A split or merged paragraph should not shift every following comparison.
        # Match by ordered numeric anchors before falling back to position.
        row["checks"] = []
        used = set()
        anchors = [[v[1] for v in traits(t)[1]] for _, t in groups[1]]
        for j, (line, value) in enumerate(groups[0]):
            anchor = [v[1] for v in traits(value)[1]]
            choices = [(abs(j - k), *groups[1][k])
                       for k in range(max(0, j - 4), min(j + 5, len(groups[1])))
                       if anchor and anchors[k] == anchor and groups[1][k][0] not in used]
            if choices:
                _, other_line, other_value = min(choices)
            elif j < len(groups[1]):
                other_line, other_value = groups[1][j]
            else:
                row["checks"].append((line, None, ["unpaired"]))
                continue
            used.add(other_line)
            flags = compare(value, other_value)
            if flags:
                row["checks"].append((line, other_line, flags))
        for n, _ in groups[1]:
            if n not in used:
                row["checks"].append((None, n, ["unpaired"]))
    return rows, errors


def review_book():
    rows, errors = [], []
    for root, items in (("chapters", authored_chapters()), ("codes/chapters/ch00/research", authored_research())):
        for item in items:
            paths = [f"{root}{suffix}/{item['file']}" for suffix in ("", "_en")]
            records, problems = review_pair(*paths, *((ROOT / p).read_text(encoding="utf-8") for p in paths))
            rows.extend(records)
            errors.extend(problems)
    return rows, errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Print location records, including lexical candidates.")
    parser.add_argument("--strict", action="store_true", help="Also fail on review candidates.")
    args = parser.parse_args()
    rows, errors = review_book()
    counts = Counter(r["kind"] for r in rows)
    counts["tagged"] = sum(bool(r.get("tag")) for r in rows)
    counts["candidates"] = sum(len(r.get("checks", [])) + bool(r.get("flags")) for r in rows)
    result = {"counts": counts, "errors": errors, "review": rows}
    if args.json:
        print(json.dumps(result, ensure_ascii=False))
    else:
        print(dict(counts))
        for problem in errors:
            print(problem)
        print("Use --json to inspect lexical candidates. Their interpretation needs review.")
    return int(bool(errors or (args.strict and counts["candidates"])))


if __name__ == "__main__":
    raise SystemExit(main())
