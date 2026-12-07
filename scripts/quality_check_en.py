#!/usr/bin/env python3
"""English-edition publication quality gate for omni-language-model-tutorial.

Verifies English chapters, monotonic equation tags, zero broken links, zero
stray CJK characters, 143 English figures provenance in figures_en/, bilingual
language bars, site_en/ pages, and dist/omni-lm-tutorial-en.pdf metadata/CTM.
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

from scripts import build_pdf_en, build_site_en, language_bars
from scripts.manifest_utils import (
    authored_chapters,
    authored_figures,
    authored_research,
    load_manifest,
)
from scripts.pdf_input_identity import verify_pdf_input_metadata

TAG_RE = re.compile(r"\\tag\{(\d+)-(\d+)\}")
MD_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)\)")
CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def check_chapters_en(manifest: dict, errors: list[str]) -> None:
    chapters = authored_chapters(manifest)
    for ch in chapters:
        path = ROOT / "chapters_en" / ch["file"]
        if not path.is_file():
            errors.append(f"Missing English chapter: {path.relative_to(ROOT)}")
            continue
        text = path.read_text(encoding="utf-8")
        # Strip language bar before checking CJK leakage
        body_no_bar = language_bars.strip_language_bar(text)
        cjk_hits = CJK_RE.findall(body_no_bar)
        if cjk_hits:
            errors.append(
                f"Stray CJK characters ({len(cjk_hits)}) in chapters_en/{ch['file']}: {''.join(cjk_hits[:12])!r}"
            )
        zh_path = ROOT / "chapters" / ch["file"]
        zh_tags = [(int(m.group(1)), int(m.group(2))) for m in TAG_RE.finditer(zh_path.read_text("utf-8"))]
        en_tags = [(int(m.group(1)), int(m.group(2))) for m in TAG_RE.finditer(text)]
        if en_tags != zh_tags:
            errors.append(f"Equation \\tag mismatch vs ZH in chapters_en/{ch['file']}: EN={len(en_tags)} vs ZH={len(zh_tags)}")
        if "../figures/" in body_no_bar:
            errors.append(f"Unconverted ../figures/ path (must use ../figures_en/) in chapters_en/{ch['file']}")
        for m in MD_LINK_RE.finditer(body_no_bar):
            target = m.group(1)
            if target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            rel_path = target.split("#", 1)[0]
            if not rel_path:
                continue
            resolved = (path.parent / rel_path).resolve()
            if not resolved.exists():
                errors.append(f"Broken relative link in chapters_en/{ch['file']}: {target}")

    for hb in authored_research(manifest):
        hb_path = ROOT / "codes" / "chapters" / "ch00" / "research_en" / hb["file"]
        if not hb_path.is_file():
            errors.append(f"Missing English research handbook: {hb_path.relative_to(ROOT)}")
            continue
        hb_body = language_bars.strip_language_bar(hb_path.read_text(encoding="utf-8"))
        hb_cjk = CJK_RE.findall(hb_body)
        if hb_cjk:
            errors.append(
                f"Stray CJK characters ({len(hb_cjk)}) in research_en/{hb['file']}: {''.join(hb_cjk[:12])!r}"
            )
        for m in MD_LINK_RE.finditer(hb_body):
            target = m.group(1)
            if target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            rel_path = target.split("#", 1)[0]
            if not rel_path:
                continue
            resolved = (hb_path.parent / rel_path).resolve()
            if not resolved.exists():
                errors.append(f"Broken relative link in research_en/{hb['file']}: {target}")


def check_figures_en(manifest: dict, errors: list[str]) -> None:
    table_path = ROOT / "scripts" / "figure_en_translations.json"
    if not table_path.is_file():
        errors.append("Missing scripts/figure_en_translations.json")
        return
    expected_table = hashlib.sha256(table_path.read_bytes()).hexdigest()[:16]
    for fig in authored_figures(manifest):
        en_rel = fig["file"].replace("figures/", "figures_en/", 1)
        fig_path = ROOT / en_rel
        if not fig_path.is_file():
            errors.append(f"Missing English figure: {en_rel}")
            continue
        with Image.open(fig_path) as img:
            info = img.info
            if info.get("TranslationScript") != "scripts/make_figures_en.py":
                errors.append(f"{en_rel}: missing TranslationScript provenance")
            if info.get("TranslationTableDigest") != expected_table:
                errors.append(f"{en_rel}: stale TranslationTableDigest (re-run make_figures_en.py)")


def check_site_en(manifest: dict, errors: list[str]) -> None:
    expected_digest = build_site_en.site_en_source_digest(manifest)
    for ch in authored_chapters(manifest):
        html_path = ROOT / "site_en" / ch["html"]
        if not html_path.is_file():
            errors.append(f"Missing EN site page: site_en/{ch['html']}")
            continue
        html = html_path.read_text(encoding="utf-8")
        if f'content="{expected_digest}"' not in html:
            errors.append(f"Stale EN site digest in site_en/{ch['html']} (re-run build_site_en.py)")
    for hb in authored_research(manifest):
        html_path = ROOT / "site_en" / "research" / hb["html"]
        if not html_path.is_file():
            errors.append(f"Missing EN research page: site_en/research/{hb['html']}")
            continue
        html = html_path.read_text(encoding="utf-8")
        if f'content="{expected_digest}"' not in html:
            errors.append(f"Stale EN site digest in site_en/research/{hb['html']} (re-run build_site_en.py)")


def check_pdf_en(manifest: dict, errors: list[str]) -> None:
    pdf_path = ROOT / "dist" / manifest["pdf_filename_en"]
    if not pdf_path.is_file():
        errors.append(f"Missing compiled EN PDF: {pdf_path.relative_to(ROOT)}")
        return
    size = pdf_path.stat().st_size
    if size == 0 or size >= int(manifest["pdf_max_bytes"]):
        errors.append(f"Invalid or oversized EN PDF ({size} bytes): {pdf_path.name}")
    reader = PdfReader(str(pdf_path))
    if "/StructTreeRoot" not in reader.trailer["/Root"]:
        errors.append("EN PDF missing /StructTreeRoot")
    if not reader.outline:
        errors.append("EN PDF missing outline bookmarks")
    scale_samples: list[tuple[int, float]] = []
    for pno, page in enumerate(reader.pages, 1):
        def _visit(text, cm, tm, _font, font_size, _p=pno):
            if (
                abs(font_size - 15.5) < 0.1
                and len(re.findall(r"[A-Za-z]", text)) >= 20
                and abs(cm[1]) < 1e-6
                and abs(tm[1]) < 1e-6
            ):
                scale_samples.append((_p, abs(cm[0] * tm[0])))
        page.extract_text(visitor_text=_visit)
    if scale_samples:
        too_small = [(p, round(s, 4)) for p, s in scale_samples if s < 0.74]
        if too_small:
            errors.append(f"EN PDF body shrunk by Chrome (CTM < 0.74): {too_small[:5]}")
    try:
        verify_pdf_input_metadata(
            reader,
            lambda d: build_pdf_en.build_combined_html_en(d, manifest),
            lambda: build_pdf_en.pdf_en_source_digest(manifest),
        )
    except Exception as exc:
        errors.append(f"EN PDF provenance metadata check failed: {exc}")


def main() -> int:
    manifest = load_manifest()
    errors: list[str] = []
    errors.extend(language_bars.sync(check=True))
    check_chapters_en(manifest, errors)
    check_figures_en(manifest, errors)
    check_site_en(manifest, errors)
    check_pdf_en(manifest, errors)

    if errors:
        print(f"=== ENGLISH QUALITY CHECK FAILED ({len(errors)} issue(s)) ===", file=sys.stderr)
        for err in errors:
            print(f"  [FAIL] {err}", file=sys.stderr)
        return 1

    print(
        f"ENGLISH QUALITY CHECK PASSED: {len(authored_chapters(manifest))} EN chapters, "
        f"{len(authored_research(manifest))} EN handbooks, {len(authored_figures(manifest))} EN figures, "
        f"site_en/ & dist/{manifest['pdf_filename_en']} verified."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
