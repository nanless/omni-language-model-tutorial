"""Synchronize GitHub-visible anchors immediately before numbered chapter and handbook headings."""
from __future__ import annotations

import argparse
from bisect import bisect_right
from collections import Counter
from pathlib import Path
import re

if __package__:
    from .build_markdown_helpers import code_block_ranges, without_chapter_anchors
    from .manifest_utils import active_architecture, is_v3_or_v4_active, load_manifest, workflow_stage
else:
    from build_markdown_helpers import code_block_ranges, without_chapter_anchors
    from manifest_utils import active_architecture, is_v3_or_v4_active, load_manifest, workflow_stage

ROOT = Path(__file__).resolve().parents[1]
# Only these exact reserved forms are managed; exercise and custom anchors survive.
# Matches 00a/00b/00c (e.g. 0a.1, 00b.1, 0c.2.1) and 44+ chapters (e.g. 1.1..44.9.9).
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


def extract_managed_anchors(text: str, *, pattern=NUMBERED) -> list[str]:
    """Return the ordered list of managed ``sec-*`` anchor names generated for ``text``."""
    seen = Counter()
    anchors: list[str] = []
    for match in outside_code(pattern, text):
        base = "sec-" + match[1].replace(".", "-")
        seen[base] += 1
        anchors.append(base if seen[base] == 1 else f"{base}-{seen[base]}")
    return anchors


def _paired_en_path(zh_path: Path) -> Path:
    stem = zh_path.stem
    if stem.endswith("_EN"):
        return zh_path
    return zh_path.with_name(f"{stem}_EN{zh_path.suffix}")


def _v3_extra_pages(root: Path, manifest: dict) -> list[Path]:
    if not is_v3_or_v4_active(manifest):
        return []
    arch = active_architecture(manifest)
    pages: list[Path] = []
    seen: set[Path] = set()
    for key in ("extension_pages", "ecosystem_pages"):
        raw = arch.get(key)
        if not isinstance(raw, list):
            continue
        for rel in raw:
            if not isinstance(rel, str) or not rel.endswith(".md"):
                continue
            p = root / rel
            if p.name == "README.md" or p.name.startswith("._"):
                continue
            if p.is_file() and p.resolve() not in seen:
                seen.add(p.resolve())
                pages.append(p)
    return pages


def _iter_targets(root: Path = ROOT, manifest: dict | None = None):
    cfg = load_manifest(root) if manifest is None else manifest
    stage = workflow_stage(cfg)
    include_en = stage != "zh_rewrite"

    ch_folders = ("chapters", "chapters_en") if include_en else ("chapters",)
    for folder in ch_folders:
        base = root / folder
        if not base.is_dir():
            continue
        for path in sorted(base.glob("*.md")):
            if path.name.startswith("._"):
                continue
            yield path, NUMBERED, False

    hb_folders = HB_FOLDERS if include_en else (HB_FOLDERS[0],)
    for folder in hb_folders:
        base = root / folder
        if not base.is_dir():
            continue
        for path in sorted(base.glob("*.md")):
            if path.name == "README.md" or path.name.startswith("._"):
                continue
            yield path, HB_NUMBERED, True

    for zh_extra in _v3_extra_pages(root, cfg):
        yield zh_extra, NUMBERED, False
        if include_en:
            en_extra = _paired_en_path(zh_extra)
            if en_extra.is_file():
                yield en_extra, NUMBERED, False


def check_bilingual_alignment(root: Path = ROOT, manifest: dict | None = None) -> list[str]:
    """Verify strict 1:1 ZH/EN anchor alignment in ``bilingual_release``; skip gracefully in ``zh_rewrite``."""
    cfg = load_manifest(root) if manifest is None else manifest
    if workflow_stage(cfg) == "zh_rewrite":
        return []

    errors: list[str] = []
    folder_pairs = (
        ("chapters", "chapters_en", NUMBERED, False),
        (HB_FOLDERS[0], HB_FOLDERS[1], HB_NUMBERED, True),
    )
    for zh_rel, en_rel, pattern, skip_readme in folder_pairs:
        zh_dir = root / zh_rel
        en_dir = root / en_rel
        zh_files = {
            p.name: p
            for p in (sorted(zh_dir.glob("*.md")) if zh_dir.is_dir() else [])
            if not p.name.startswith("._") and (not skip_readme or p.name != "README.md")
        }
        en_files = {
            p.name: p
            for p in (sorted(en_dir.glob("*.md")) if en_dir.is_dir() else [])
            if not p.name.startswith("._") and (not skip_readme or p.name != "README.md")
        }
        for name in sorted(set(zh_files) - set(en_files)):
            errors.append(f"Missing EN counterpart for {zh_rel}/{name} (expected {en_rel}/{name})")
        for name in sorted(set(en_files) - set(zh_files)):
            errors.append(f"Missing ZH counterpart for {en_rel}/{name} (expected {zh_rel}/{name})")
        for name in sorted(set(zh_files) & set(en_files)):
            zh_anchors = extract_managed_anchors(zh_files[name].read_text(encoding="utf-8"), pattern=pattern)
            en_anchors = extract_managed_anchors(en_files[name].read_text(encoding="utf-8"), pattern=pattern)
            if zh_anchors != en_anchors:
                zh_only = sorted(set(zh_anchors) - set(en_anchors))
                en_only = sorted(set(en_anchors) - set(zh_anchors))
                errors.append(
                    f"Anchor parity mismatch between {zh_rel}/{name} ({len(zh_anchors)}) "
                    f"and {en_rel}/{name} ({len(en_anchors)}): zh_only={zh_only[:5]}, en_only={en_only[:5]}"
                )

    for zh_extra in _v3_extra_pages(root, cfg):
        en_extra = _paired_en_path(zh_extra)
        zh_disp = zh_extra.relative_to(root).as_posix()
        en_disp = en_extra.relative_to(root).as_posix()
        if not en_extra.is_file():
            errors.append(f"Missing EN counterpart for {zh_disp} (expected {en_disp})")
            continue
        zh_anchors = extract_managed_anchors(zh_extra.read_text(encoding="utf-8"), pattern=NUMBERED)
        en_anchors = extract_managed_anchors(en_extra.read_text(encoding="utf-8"), pattern=NUMBERED)
        if zh_anchors != en_anchors:
            errors.append(
                f"Anchor parity mismatch between {zh_disp} ({len(zh_anchors)}) and {en_disp} ({len(en_anchors)})"
            )
    return errors


def run_anchor_sync(
    *,
    write: bool = False,
    check: bool = False,
    root: Path = ROOT,
    manifest: dict | None = None,
) -> tuple[int, list[str], list[str]]:
    cfg = load_manifest(root) if manifest is None else manifest
    changed: list[str] = []
    for path, pattern, include_single in _iter_targets(root=root, manifest=cfg):
        original = path.read_bytes().decode("utf-8")
        updated = synchronized(original, pattern=pattern, include_single=include_single)
        if updated != original:
            changed.append(path.relative_to(root).as_posix())
            if write:
                path.write_bytes(updated.encode("utf-8"))
    parity_errors = check_bilingual_alignment(root=root, manifest=cfg) if check else []
    exit_code = int((bool(changed) or bool(parity_errors)) and check)
    return exit_code, changed, parity_errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    rc, changed, parity_errors = run_anchor_sync(write=args.write, check=args.check, root=ROOT)
    if changed:
        print(("Updated " if args.write else "Run scripts/chapter_anchors.py --write for ") + ", ".join(changed))
    if parity_errors:
        for err in parity_errors:
            print(f"[EN-PARITY] {err}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
