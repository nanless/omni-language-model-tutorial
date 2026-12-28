#!/usr/bin/env python3
"""Maintain the GitHub-visible 中文 / English switch line at the top of every bilingual Markdown pair.

Usage (from repository root):
    .venv/bin/python scripts/language_bars.py           # insert / refresh every bar
    .venv/bin/python scripts/language_bars.py --check   # read-only verification
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.manifest_utils import load_manifest, workflow_stage

MARK = "🌐"
BAR_LINE = re.compile(r"^🌐 [^\n]*\n?", re.M)

CH = ROOT / "chapters"
CH_EN = ROOT / "chapters_en"
EX = ROOT / "exercises"
EX_EN = ROOT / "exercises_en"
RS = ROOT / "codes" / "chapters" / "ch00" / "research"
RS_EN = ROOT / "codes" / "chapters" / "ch00" / "research_en"

_SUFFIXED = (
    "AGENTS.md",
    "README.md",
    "scripts/README.md",
    "codes/chapters/README.md",
    "codes/toys/README.md",
    "workshops/README.md",
    "codes/chapters/ch00/COVERAGE.md",
    "codes/chapters/ch00/THIRD_PARTY.md",
    "codes/chapters/ch00/upstream/README.md",
    "assets/readme/lab/README.md",
    "assets/audio/v2/README.md",
    "scripts/vendor/mathjax-3.2.2/README.md",
    "ecosystem/README.md",
    "docs/extensions/README.md",
)

_SUFFIXED_SCAN_DIRS = (
    "ecosystem",
    "docs/extensions",
)


def _get_workflow_stage(root: Path = ROOT) -> str:
    manifest_file = Path(root) / "scripts" / "book_manifest.json"
    if not manifest_file.is_file():
        return "bilingual_release"
    return workflow_stage(load_manifest(root))


def _raw_pairs(root: Path = ROOT) -> list[tuple[Path, Path]]:
    """Return all candidate (Chinese, English) document pairs in deterministic order."""
    base = Path(root)
    ch_dir = base / "chapters"
    ch_en_dir = base / "chapters_en"
    ex_dir = base / "exercises"
    ex_en_dir = base / "exercises_en"
    rs_dir = base / "codes" / "chapters" / "ch00" / "research"
    rs_en_dir = base / "codes" / "chapters" / "ch00" / "research_en"

    result: list[tuple[Path, Path]] = []
    seen_zh: set[Path] = set()

    for zh_rel in _SUFFIXED:
        zh_path = base / zh_rel
        en_path = base / zh_rel.replace(".md", "_EN.md")
        result.append((zh_path, en_path))
        seen_zh.add(zh_path)

    for rel_dir in _SUFFIXED_SCAN_DIRS:
        scan_dir = base / rel_dir
        if not scan_dir.is_dir():
            continue
        for md_path in sorted(scan_dir.glob("*.md")):
            if md_path.name.endswith("_EN.md") or md_path in seen_zh:
                continue
            en_path = md_path.with_name(f"{md_path.stem}_EN.md")
            result.append((md_path, en_path))
            seen_zh.add(md_path)

    if ch_dir.is_dir():
        result += [(path, ch_en_dir / path.name) for path in sorted(ch_dir.glob("*.md"))]
    if ex_dir.is_dir():
        result += [(path, ex_en_dir / path.name) for path in sorted(ex_dir.glob("*.md"))]
    if rs_dir.is_dir():
        result += [(path, rs_en_dir / path.name) for path in sorted(rs_dir.glob("*.md"))]
    return result


def pairs(*, stage: str | None = None, root: Path = ROOT) -> list[tuple[Path, Path]]:
    """Return active (Chinese, English) document pairs in deterministic order.

    In ``workflow_stage == "zh_rewrite"``, newly added Chinese drafts that do not yet
    have a corresponding English counterpart are exempted so Chinese authoring is not
    blocked. In ``bilingual_release``, every candidate pair is strictly enforced.
    """
    active_stage = stage or _get_workflow_stage(root)
    candidates = _raw_pairs(root)
    if active_stage != "zh_rewrite":
        return candidates
    return [
        (zh, en)
        for zh, en in candidates
        if not (zh.is_file() and not en.is_file())
    ]


def _relative(target: Path, start: Path) -> str:
    return os.path.relpath(target, start.parent).replace(os.sep, "/")


def bar_for(path: Path, other: Path, *, english: bool) -> str:
    link = _relative(other, path)
    if english:
        return f"{MARK} [简体中文]({link}) ｜ **English**"
    return f"{MARK} **简体中文** ｜ [English]({link})"


def strip_language_bar(text: str) -> str:
    match = BAR_LINE.search(text)
    if not match or match.start() > 600:
        return text
    end = match.end()
    blank = re.match(r"[ \t]*\n", text[end:])
    if blank:
        end += blank.end()
    return text[: match.start()] + text[end:]


def with_bar(text: str, bar: str) -> str:
    text = strip_language_bar(text)
    first, sep, rest = text.partition("\n")
    if first.startswith("# "):
        return f"{first}\n\n{bar}\n\n{rest.lstrip(chr(10))}" if sep else f"{first}\n\n{bar}\n"
    return f"{bar}\n\n{text}"


def sync(check: bool, *, stage: str | None = None, root: Path = ROOT) -> list[str]:
    base = Path(root)
    problems: list[str] = []
    for zh, en in pairs(stage=stage, root=base):
        for path, other, english in ((zh, en, False), (en, zh, True)):
            if not path.is_file() or not other.is_file():
                problems.append(
                    f"missing pair member: {path.relative_to(base)} / {other.relative_to(base)}"
                )
                continue
            old = path.read_text(encoding="utf-8")
            new = with_bar(old, bar_for(path, other, english=english))
            if new != old:
                if check:
                    problems.append(f"language bar missing or stale: {path.relative_to(base)}")
                else:
                    path.write_text(new, encoding="utf-8", newline="\n")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify only; never write")
    parser.add_argument("--write", action="store_true", help="insert or refresh language bars (default)")
    args = parser.parse_args(argv)
    problems = sync(args.check)
    for item in problems:
        print(item, file=sys.stderr)
    if problems:
        return 1
    count = sum(2 for _ in pairs())
    print(f"language bars {'verified' if args.check else 'synchronized'}: {count} documents")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
