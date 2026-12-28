#!/usr/bin/env python3
"""Static layout and Unicode audit for compiled course PDFs.

Checks every target PDF discovered from ``dist/PDF_MANIFEST.json`` (or
``scripts/book_manifest.json`` when the release manifest is absent):
1. Wrapped ``<pre>`` rule-line fragments (a short rule line directly under a
   full-width rule line).
2. Zero Kangxi Radicals and CJK Radicals Supplement characters
   (``U+2E80–U+2EFF``, ``U+2F00–U+2FDF``) across all pages.
3. Orphan tail pages (last page with overly short body text after stripping
   running headers/footers, while exempting legitimate Top-18 glossary card
   pages or short cover/closing-only documents).

The check is read-only and prints every suspicious finding so pages can be
inspected as PNGs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import manifest_utils

RULE_ONLY = re.compile(r"^[\s=\-─━_*~]{3,}$")
KANGXI_RADICAL_RE = re.compile(r"[\u2e80-\u2eff\u2f00-\u2fdf]")
PAGE_NUMBER_LINE_RE = re.compile(r"^\d+\s*/\s*\d+$")
RUNNING_HEADER_RE = re.compile(
    r"^(?:Omni\s*&\s*Speech\s*LM\s*Tutorial\b.*|Vol\.\s*[0-9IVX]+\s*-\s*.*)$"
)
EXEMPT_TAIL_MARKER_RE = re.compile(
    r"(?:Top\s*18\s*(?:Terms|核心术语速查卡|Core\s+Terms)|核心术语速查卡|vol-glossary-card)",
    re.IGNORECASE,
)
ORPHAN_TAIL_MIN_CHARS = 60


def discover_target_pdfs(dist_dir: Path) -> list[str]:
    """Enumerate target PDF filenames from ``dist/PDF_MANIFEST.json`` or ``book_manifest.json``."""
    pdf_manifest_path = dist_dir / "PDF_MANIFEST.json"
    if pdf_manifest_path.is_file():
        data = json.loads(pdf_manifest_path.read_text(encoding="utf-8"))
        volumes = data.get("volumes")
        if isinstance(volumes, list) and volumes:
            names: list[str] = []
            seen: set[str] = set()
            for entry in volumes:
                if not isinstance(entry, dict):
                    continue
                fname = str(entry.get("file") or "").strip()
                if not fname and entry.get("path"):
                    fname = Path(str(entry["path"])).name
                if fname and fname not in seen:
                    seen.add(fname)
                    names.append(fname)
            if names:
                return names

    manifest = manifest_utils.load_manifest(ROOT)
    arch = manifest_utils.active_architecture(manifest)
    vol_specs = arch.get("pdf_volumes") if isinstance(arch, dict) else {}
    vol_keys = manifest_utils.active_volume_keys(manifest)
    names = []
    seen = set()
    for lang_prefix in ("omni-lm-tutorial", "omni-lm-tutorial-en"):
        for vol_key in vol_keys:
            spec = vol_specs.get(vol_key) if isinstance(vol_specs, dict) else None
            slug = str(spec.get("slug") or "").strip() if isinstance(spec, dict) else ""
            if not slug:
                m = re.match(r"^(vol\d+)", vol_key)
                slug = m.group(1) if m else vol_key
            fname = f"{lang_prefix}-{slug}.pdf"
            if fname not in seen:
                seen.add(fname)
                names.append(fname)
    for compat_key in ("pdf_filename_zh", "pdf_filename_en"):
        compat_name = str(manifest.get(compat_key) or "").strip()
        if compat_name and compat_name not in seen and (dist_dir / compat_name).is_file():
            seen.add(compat_name)
            names.append(compat_name)
    return names


def _strip_running_header_footer(text: str) -> str:
    """Remove standard running headers and page-number footers from extracted page text."""
    kept: list[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if PAGE_NUMBER_LINE_RE.fullmatch(line):
            continue
        if RUNNING_HEADER_RE.fullmatch(line):
            continue
        kept.append(line)
    return "\n".join(kept)


def _check_orphan_tail(page_texts: list[str]) -> tuple[bool, int, str]:
    """Return ``(is_orphan, body_chars, preview)`` for the final page of a compiled PDF."""
    if len(page_texts) <= 2:
        return False, len(page_texts[-1].strip()) if page_texts else 0, ""
    last_raw = page_texts[-1]
    if EXEMPT_TAIL_MARKER_RE.search(last_raw):
        return False, len(last_raw.strip()), ""
    body = _strip_running_header_footer(last_raw)
    compact_len = len(re.sub(r"\s+", "", body))
    if compact_len < ORPHAN_TAIL_MIN_CHARS:
        preview = " / ".join(body.splitlines()[:3])[:120]
        return True, compact_len, preview
    return False, compact_len, ""


def audit_pdf(pdf: Path) -> dict[str, object]:
    """Run wrapped-rule, Kangxi-radical, and orphan-tail checks in a single pass."""
    wrapped: list[tuple[int, str, str]] = []
    kangxi: list[tuple[int, list[str]]] = []
    page_texts: list[str] = []

    reader = PdfReader(str(pdf))
    for number, page in enumerate(reader.pages, 1):
        text = page.extract_text() or ""
        page_texts.append(text)

        lines = [ln.rstrip() for ln in text.splitlines()]
        for idx in range(1, len(lines)):
            prev, cur = lines[idx - 1], lines[idx]
            if not RULE_ONLY.match(cur) or RULE_ONLY.match(prev) is None:
                continue
            # A short rule fragment right below a much longer rule line = wrapped rule.
            if 3 <= len(cur.strip()) <= 20 and len(prev.strip()) >= 60:
                wrapped.append((number, prev.strip()[:24] + "…", cur.strip()))

        hits = KANGXI_RADICAL_RE.findall(text)
        if hits:
            kangxi.append((number, sorted(set(hits))))

    is_orphan, tail_chars, tail_preview = _check_orphan_tail(page_texts)
    return {
        "pages": len(page_texts),
        "wrapped": wrapped,
        "kangxi": kangxi,
        "orphan_tail": (len(page_texts), tail_chars, tail_preview) if is_orphan else None,
    }


def suspicious_pages(pdf: Path) -> list[tuple[int, str, str]]:
    """Backward-compatible wrapper returning wrapped rule-line pages only."""
    return list(audit_pdf(pdf)["wrapped"])  # type: ignore[arg-type]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dist", type=Path, default=ROOT / "dist")
    args = parser.parse_args(argv)

    volumes = discover_target_pdfs(args.dist)
    if not volumes:
        print(f"ERROR: no target PDFs discovered for {args.dist}", file=sys.stderr)
        return 2

    missing = [name for name in volumes if not (args.dist / name).is_file()]
    if missing:
        print(f"ERROR: missing PDF(s) under {args.dist}: {', '.join(missing)}", file=sys.stderr)
        return 2

    total_wraps = 0
    total_kangxi = 0
    total_orphans = 0
    sha_cache: dict[str, dict[str, object]] = {}

    for name in volumes:
        pdf_path = args.dist / name
        digest = hashlib.sha256(pdf_path.read_bytes()).hexdigest()
        result = sha_cache.get(digest)
        if result is None:
            result = audit_pdf(pdf_path)
            sha_cache[digest] = result

        wraps: list[tuple[int, str, str]] = result["wrapped"]  # type: ignore[assignment]
        kangxi: list[tuple[int, list[str]]] = result["kangxi"]  # type: ignore[assignment]
        orphan: tuple[int, int, str] | None = result["orphan_tail"]  # type: ignore[assignment]

        total_wraps += len(wraps)
        total_kangxi += len(kangxi)
        if orphan is not None:
            total_orphans += 1

        orphan_status = "orphan" if orphan is not None else "ok"
        print(
            f"{name}: {len(wraps)} wrapped rule line(s), "
            f"{len(kangxi)} Kangxi radical page(s), tail={orphan_status}"
        )
        for number, prev, cur in wraps:
            print(f"  [wrap] p.{number}: {prev}  /  {cur!r}")
        for number, chars in kangxi:
            codes = ", ".join(f"U+{ord(ch):04X}" for ch in chars)
            print(f"  [kangxi] p.{number}: {codes}")
        if orphan is not None:
            pnum, nchars, preview = orphan
            print(f"  [orphan-tail] p.{pnum}: {nchars} body char(s) ({preview!r})")

    print(
        f"TOTAL across {len(volumes)} PDF(s): "
        f"wrapped={total_wraps}, kangxi_pages={total_kangxi}, orphan_tails={total_orphans}"
    )
    return 1 if (total_wraps or total_kangxi or total_orphans) else 0


if __name__ == "__main__":
    sys.exit(main())
