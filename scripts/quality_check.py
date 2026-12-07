#!/usr/bin/env python3
"""Publication quality gate for omni-language-model-tutorial.

Verifies manifest integrity, authored chapters, equation tags, relative links,
PNG provenance digests, SOURCES.lock.json, static site HTML, and tagged PDF metadata/bookmarks.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import re
import sys

from PIL import Image
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from codes.chapters.ch00.io_contracts import strict_json_loads
from scripts import build_pdf, build_site
from scripts.manifest_utils import (
    authored_chapters,
    authored_figures,
    authored_labs,
    authored_research,
    load_manifest,
)
from scripts.pdf_input_identity import verify_pdf_input_metadata

TAG_RE = re.compile(r"\\tag\{(\d+)-(\d+)\}")
MD_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)\)")


def check_chapters(manifest: dict, errors: list[str]) -> None:
    chapters = authored_chapters(manifest)
    if not chapters:
        errors.append("No authored chapters registered in scripts/book_manifest.json")
        return
    for ch in chapters:
        path = ROOT / "chapters" / ch["file"]
        if not path.is_file():
            errors.append(f"Missing authored chapter: {path.relative_to(ROOT)}")
            continue
        text = path.read_text(encoding="utf-8")
        # Monotonic \tag{c-k}
        tags = [(int(m.group(1)), int(m.group(2))) for m in TAG_RE.finditer(text)]
        if tags:
            ks = [k for _, k in tags]
            if ks != list(range(1, len(ks) + 1)):
                errors.append(f"Non-monotonic \\tag numbering in {ch['file']}: {ks}")
        # Verify relative links resolve on disk
        for m in MD_LINK_RE.finditer(text):
            target = m.group(1)
            if target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            rel_path = target.split("#", 1)[0]
            if not rel_path:
                continue
            resolved = (path.parent / rel_path).resolve()
            if not resolved.exists():
                errors.append(f"Broken relative link in {ch['file']}: {target}")


def check_figures(manifest: dict, errors: list[str]) -> None:
    for fig in authored_figures(manifest):
        fig_path = ROOT / fig["file"]
        script_path = ROOT / fig["script"]
        if not fig_path.is_file():
            errors.append(f"Missing authored figure: {fig['file']}")
            continue
        if not script_path.is_file():
            errors.append(f"Missing figure script: {fig['script']}")
            continue
        with Image.open(fig_path) as img:
            info = img.info
            expected_digest = hashlib.sha256(script_path.read_bytes()).hexdigest()[:16]
            if info.get("SourceScript") != fig["script"]:
                errors.append(f"{fig['file']}: SourceScript metadata mismatch ({info.get('SourceScript')})")
            if info.get("SourceScriptDigest") != expected_digest:
                errors.append(f"{fig['file']}: stale SourceScriptDigest (re-run {fig['script']})")


def check_labs(manifest: dict, errors: list[str]) -> None:
    autoplay_attr = re.compile(r"<(?:audio|video)\b[^>]*\bautoplay\b", re.I)
    for lab in authored_labs(manifest):
        path = ROOT / lab["file"]
        if not path.is_file():
            errors.append(f"Missing authored browser lab: {lab['file']}")
            continue
        text = path.read_text(encoding="utf-8")
        if autoplay_attr.search(text):
            errors.append(f"Browser lab must not enable audio/video autoplay attribute: {lab['file']}")


def check_lockfile(manifest: dict, errors: list[str]) -> None:
    lock_path = ROOT / "codes" / "chapters" / "ch00" / "SOURCES.lock.json"
    if not lock_path.is_file():
        errors.append("Missing codes/chapters/ch00/SOURCES.lock.json")
        return
    data = strict_json_loads(lock_path.read_bytes())
    repos = data.get("repositories", [])
    if len(repos) < 139:
        errors.append(f"SOURCES.lock.json expected >=139 verified repositories, got {len(repos)}")
    urls = [r["url"] for r in repos]
    if len(urls) != len(set(urls)):
        errors.append("SOURCES.lock.json contains duplicate repository URLs")
    for r in repos:
        for req in ("id", "category", "name", "url", "code_license", "weight_license"):
            if not r.get(req):
                errors.append(f"SOURCES.lock.json entry {r.get('id')} missing {req}")


def check_site(manifest: dict, errors: list[str]) -> None:
    expected_digest = build_site.site_source_digest(manifest)
    for ch in authored_chapters(manifest):
        html_path = ROOT / "site" / ch["html"]
        if not html_path.is_file():
            errors.append(f"Missing site page: site/{ch['html']}")
            continue
        html = html_path.read_text(encoding="utf-8")
        if f'content="{expected_digest}"' not in html:
            errors.append(f"Stale site page digest in site/{ch['html']} (re-run build_site.py)")
    for hb in authored_research(manifest):
        html_path = ROOT / "site" / "research" / hb["html"]
        if not html_path.is_file():
            errors.append(f"Missing site research page: site/research/{hb['html']}")


def check_pdf(manifest: dict, errors: list[str]) -> None:
    pdf_path = ROOT / "dist" / manifest["pdf_filename_zh"]
    if not pdf_path.is_file():
        errors.append(f"Missing compiled PDF: {pdf_path.relative_to(ROOT)}")
        return
    size = pdf_path.stat().st_size
    if size == 0 or size >= int(manifest["pdf_max_bytes"]):
        errors.append(f"Invalid or oversized PDF ({size} bytes): {pdf_path.name}")
    reader = PdfReader(str(pdf_path))
    if "/StructTreeRoot" not in reader.trailer["/Root"]:
        errors.append("PDF missing /StructTreeRoot (must export tagged PDF)")
    if not reader.outline:
        errors.append("PDF missing outline bookmarks")
    # Verify body scale CTM >= 0.74 (normal 96px -> 72pt is 0.75; rejects Chrome shrink-to-fit)
    scale_samples: list[tuple[int, float]] = []
    for pno, page in enumerate(reader.pages, 1):
        def _visit(text, cm, tm, _font, font_size, _p=pno):
            if (
                abs(font_size - 16.0) < 0.05
                and len(re.findall(r"[\u4e00-\u9fff]", text)) >= 8
                and abs(cm[1]) < 1e-6
                and abs(tm[1]) < 1e-6
            ):
                scale_samples.append((_p, abs(cm[0] * tm[0])))
        page.extract_text(visitor_text=_visit)
    if scale_samples:
        too_small = [(p, round(s, 4)) for p, s in scale_samples if s < 0.74]
        if too_small:
            errors.append(f"PDF body shrunk by Chrome (CTM < 0.74): {too_small[:5]}")
    try:
        verify_pdf_input_metadata(
            reader,
            lambda d: build_pdf.build_combined_html(d, manifest),
            lambda: build_pdf.pdf_source_digest(manifest),
        )
    except Exception as exc:
        errors.append(f"PDF provenance metadata check failed: {exc}")


def main() -> int:
    manifest = load_manifest()
    errors: list[str] = []
    check_chapters(manifest, errors)
    check_figures(manifest, errors)
    check_labs(manifest, errors)
    check_lockfile(manifest, errors)
    check_site(manifest, errors)
    check_pdf(manifest, errors)

    if errors:
        print(f"=== QUALITY CHECK FAILED ({len(errors)} issue(s)) ===", file=sys.stderr)
        for err in errors:
            print(f"  [FAIL] {err}", file=sys.stderr)
        return 1

    print(
        f"QUALITY CHECK PASSED: {len(authored_chapters(manifest))} authored chapters, "
        f"{len(authored_research(manifest))} research handbooks, "
        f"{len(authored_figures(manifest))} figures, {len(authored_labs(manifest))} labs, "
        f"site/ & dist/{manifest['pdf_filename_zh']} verified."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
