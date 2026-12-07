#!/usr/bin/env python3
"""English-edition publication quality gate for omni-language-model-tutorial.

Independent hardcoded-baseline verifier covering:
- 78 bilingual language-bar Markdown documents via ``scripts.language_bars``
- 24 EN chapters & 7 EN research handbooks (zero stray CJK, exact ZH==EN
  549 \\tag equation & 331 <a id="eXX-YY"></a> anchor parity, zero ../figures/
  leaks, zero collapsed blockquote bullet lists, zero unescaped table math |,
  zero broken links, zero denylisted arXiv IDs, zero retired acronyms)
- 143 EN figures & provenance parity via ``scripts.portable_figure_report_checks``
- Full ``site_en/`` HTML accessibility, offline, audio (110 tags), and anchor contracts
- Tagged PDF/UA monograph ``dist/omni-lm-tutorial-en.pdf`` (/Lang=en-US,
  >=15000 /Formula & /ActualText, >=500 /LBody, /RoleMap, XMP ``pdfuaid:part``,
  cover-page hygiene rejecting ``bilingual_complete``, min_CTM >= 0.74,
  0 broken/file:// links, and canonical HTML input provenance).
"""
from __future__ import annotations

from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import build_pdf_en, build_site_en, language_bars, portable_figure_report_checks
from scripts.manifest_utils import (
    authored_chapters,
    authored_figures,
    authored_research,
    load_manifest,
)
from scripts.quality_check import (
    ALL_TAG_RE,
    EXERCISE_ANCHOR_RE,
    TAG_RE,
    build_denylist_regexes,
    check_markdown_hygiene,
    verify_pdf_contract,
    verify_site_contract,
)

# ---------------------------------------------------------------------------
# Hardcoded Publication Baselines (NEVER derived solely from globs/manifests)
# ---------------------------------------------------------------------------

EXPECTED_CHAPTERS = 24
EXPECTED_RESEARCH = 7
EXPECTED_FIGURES = 143
EXPECTED_EXERCISES = 331
EXPECTED_EQUATIONS = 549
EXPECTED_SITE_AUDIO_TAGS = 110
EXPECTED_SITE_MIN_EQ_ANCHORS = 500
EXPECTED_LANGUAGE_BAR_DOCS = 78
EXPECTED_PDF_MIN_PAGES = 500
EXPECTED_PDF_MIN_FORMULAS = 15000
EXPECTED_PDF_MIN_LBODY = 500

CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def check_language_bars(errors: list[str]) -> None:
    doc_count = len(language_bars.pairs()) * 2
    if doc_count != EXPECTED_LANGUAGE_BAR_DOCS:
        errors.append(
            f"Expected exactly {EXPECTED_LANGUAGE_BAR_DOCS} bilingual language-bar documents, got {doc_count}"
        )
    errors.extend(language_bars.sync(check=True))


def check_chapters_en(manifest: dict, errors: list[str]) -> None:
    chapters = authored_chapters(manifest)
    research = authored_research(manifest)

    if len(chapters) != EXPECTED_CHAPTERS:
        errors.append(
            f"Expected exactly {EXPECTED_CHAPTERS} authored EN chapters in scripts/book_manifest.json, "
            f"got {len(chapters)}"
        )
    if len(research) != EXPECTED_RESEARCH:
        errors.append(
            f"Expected exactly {EXPECTED_RESEARCH} authored EN research handbooks in scripts/book_manifest.json, "
            f"got {len(research)}"
        )

    expected_ch_files = {ch["file"] for ch in chapters}
    actual_ch_files = {p.name for p in (ROOT / "chapters_en").glob("*.md")}
    if actual_ch_files != expected_ch_files or len(actual_ch_files) != EXPECTED_CHAPTERS:
        missing = sorted(expected_ch_files - actual_ch_files)
        extra = sorted(actual_ch_files - expected_ch_files)
        errors.append(
            f"chapters_en/*.md inventory differs from hardcoded {EXPECTED_CHAPTERS} baseline "
            f"(actual={len(actual_ch_files)}, missing={missing[:5]}, extra={extra[:5]})"
        )

    research_en_dir = ROOT / "codes" / "chapters" / "ch00" / "research_en"
    expected_rs_files = {hb["file"] for hb in research}
    actual_rs_files = {p.name for p in research_en_dir.glob("*.md")}
    if actual_rs_files != expected_rs_files or len(actual_rs_files) != EXPECTED_RESEARCH:
        missing = sorted(expected_rs_files - actual_rs_files)
        extra = sorted(actual_rs_files - expected_rs_files)
        errors.append(
            f"codes/chapters/ch00/research_en/*.md inventory differs from hardcoded {EXPECTED_RESEARCH} baseline "
            f"(actual={len(actual_rs_files)}, missing={missing[:5]}, extra={extra[:5]})"
        )

    deny_arxiv_re, retired_re = build_denylist_regexes(manifest)
    total_en_tags = 0
    seen_en_exercises: set[str] = set()
    total_en_exercises = 0

    for ch in chapters:
        path = ROOT / "chapters_en" / ch["file"]
        display = f"chapters_en/{ch['file']}"
        if not path.is_file():
            errors.append(f"Missing English chapter: {display}")
            continue
        text = path.read_text(encoding="utf-8")
        body_no_bar = language_bars.strip_language_bar(text)

        cjk_hits = CJK_RE.findall(body_no_bar)
        if cjk_hits:
            errors.append(
                f"Stray CJK characters ({len(cjk_hits)}) in {display}: {''.join(cjk_hits[:12])!r}"
            )

        zh_path = ROOT / "chapters" / ch["file"]
        zh_text = zh_path.read_text(encoding="utf-8") if zh_path.is_file() else ""

        # Exact ZH == EN \tag parity (both monotonic numeric \tag{c-k} and all \tag{...})
        zh_num_tags = [(int(m.group(1)), int(m.group(2))) for m in TAG_RE.finditer(zh_text)]
        en_num_tags = [(int(m.group(1)), int(m.group(2))) for m in TAG_RE.finditer(text)]
        if en_num_tags:
            ks = [k for _, k in en_num_tags]
            if ks != list(range(1, len(ks) + 1)):
                errors.append(f"Non-monotonic \\tag numbering in {display}: {ks}")
        if en_num_tags != zh_num_tags:
            errors.append(
                f"Numeric equation \\tag mismatch vs ZH in {display}: EN={len(en_num_tags)} vs ZH={len(zh_num_tags)}"
            )
        zh_all_tags = ALL_TAG_RE.findall(zh_text)
        en_all_tags = ALL_TAG_RE.findall(text)
        if en_all_tags != zh_all_tags:
            errors.append(
                f"All \\tag sequence mismatch vs ZH in {display}: EN={len(en_all_tags)} vs ZH={len(zh_all_tags)}"
            )
        total_en_tags += len(en_all_tags)

        # Exact ZH == EN <a id="eXX-YY"></a> exercise anchor parity
        zh_ex = EXERCISE_ANCHOR_RE.findall(zh_text)
        en_ex = EXERCISE_ANCHOR_RE.findall(text)
        if en_ex != zh_ex:
            errors.append(
                f"Exercise anchor mismatch vs ZH in {display}: EN={len(en_ex)} vs ZH={len(zh_ex)}"
            )
        for ex_id in en_ex:
            total_en_exercises += 1
            if ex_id in seen_en_exercises:
                errors.append(f"Duplicate exercise anchor {ex_id!r} in {display}")
            seen_en_exercises.add(ex_id)

        if "../figures/" in body_no_bar:
            errors.append(f"Unconverted ../figures/ path (must use ../figures_en/) in {display}")

        check_markdown_hygiene(path, body_no_bar, display, deny_arxiv_re, retired_re, errors)

    if total_en_tags != EXPECTED_EQUATIONS:
        errors.append(
            f"Expected exactly {EXPECTED_EQUATIONS} total \\tag equations across chapters_en/, got {total_en_tags}"
        )
    if total_en_exercises != EXPECTED_EXERCISES or len(seen_en_exercises) != EXPECTED_EXERCISES:
        errors.append(
            f"Expected exactly {EXPECTED_EXERCISES} unique exercise anchors across chapters_en/, "
            f"got total={total_en_exercises}, unique={len(seen_en_exercises)}"
        )

    for hb in research:
        hb_path = research_en_dir / hb["file"]
        display = f"codes/chapters/ch00/research_en/{hb['file']}"
        if not hb_path.is_file():
            errors.append(f"Missing English research handbook: {display}")
            continue
        hb_body = language_bars.strip_language_bar(hb_path.read_text(encoding="utf-8"))
        hb_cjk = CJK_RE.findall(hb_body)
        if hb_cjk:
            errors.append(
                f"Stray CJK characters ({len(hb_cjk)}) in {display}: {''.join(hb_cjk[:12])!r}"
            )
        check_markdown_hygiene(hb_path, hb_body, display, deny_arxiv_re, retired_re, errors)


def check_figures_en(manifest: dict, errors: list[str]) -> None:
    figs = authored_figures(manifest)
    if len(figs) != EXPECTED_FIGURES:
        errors.append(
            f"Expected exactly {EXPECTED_FIGURES} authored figures in scripts/book_manifest.json, got {len(figs)}"
        )
    portable_figure_report_checks.check_portable_figure_reports(errors, root=ROOT, check_en=True)


def check_site_en(manifest: dict, errors: list[str]) -> None:
    expected_digest = build_site_en.site_en_source_digest(manifest)
    verify_site_contract(
        ROOT / "site_en",
        manifest,
        expected_digest,
        errors,
        expected_chapters=EXPECTED_CHAPTERS,
        expected_research=EXPECTED_RESEARCH,
        expected_figures=EXPECTED_FIGURES,
        expected_exercises=EXPECTED_EXERCISES,
        expected_audio_tags=EXPECTED_SITE_AUDIO_TAGS,
        expected_min_eq_anchors=EXPECTED_SITE_MIN_EQ_ANCHORS,
        check_audio_wav_inventory=False,
    )


def check_pdf_en(manifest: dict, errors: list[str]) -> None:
    pdf_path = ROOT / "dist" / manifest["pdf_filename_en"]
    verify_pdf_contract(
        pdf_path,
        manifest,
        errors,
        expected_lang="en-US",
        expected_font_size=15.5,
        expected_min_pages=EXPECTED_PDF_MIN_PAGES,
        expected_min_formulas=EXPECTED_PDF_MIN_FORMULAS,
        expected_min_lbody=EXPECTED_PDF_MIN_LBODY,
        html_builder=lambda d: build_pdf_en.build_combined_html_en(d, manifest),
        digest_fn=lambda: build_pdf_en.pdf_en_source_digest(manifest),
        label="EN PDF",
    )


def main() -> int:
    manifest = load_manifest()
    errors: list[str] = []
    check_language_bars(errors)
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
        f"ENGLISH QUALITY CHECK PASSED: {EXPECTED_LANGUAGE_BAR_DOCS} language-bar docs, "
        f"{EXPECTED_CHAPTERS} EN chapters, {EXPECTED_RESEARCH} EN handbooks, "
        f"{EXPECTED_FIGURES} EN figures & 88 reports, {EXPECTED_EXERCISES} exercises, "
        f"{EXPECTED_EQUATIONS} equation tags, {EXPECTED_SITE_AUDIO_TAGS} site_en players, "
        f"site_en/ & dist/{manifest['pdf_filename_en']} verified."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
