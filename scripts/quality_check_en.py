#!/usr/bin/env python3
"""English-edition publication quality gate for omni-language-model-tutorial.

Manifest-driven (`scripts/book_manifest.json` Single Source of Truth + `quality_floors`)
and chapter-by-chapter 1:1 ZH==EN parity verifier covering:
- Bilingual language-bar Markdown documents via ``scripts.language_bars``
- Authored EN chapters & EN research handbooks (zero stray CJK, chapter-by-chapter
  1:1 ZH==EN \\tag equation, <a id="eXX-YY"></a> exercise, figure, ../figures_en/svg/*.svg
  SVG allowlist, and audio link parity, zero ../figures/ leaks, zero collapsed
  blockquote bullet lists, zero unescaped table math |, zero broken links, zero
  denylisted arXiv IDs, zero retired acronyms)
- Registered EN figures & provenance parity via ``scripts.portable_figure_report_checks``
- Full ``site_en/`` HTML accessibility, offline, audio parity, and anchor contracts
- Tagged PDF/UA 9-volume hardcover series (v3.0 ``Vol.0–Vol.8``:
  ``dist/omni-lm-tutorial-en-vol{0..8}.pdf`` via ``book_manifest.json`` &
  ``dist/PDF_MANIFEST.json``, preserving legacy compatibility alias checks
  when configured): /Lang=en-US, per-volume /Formula, /ActualText & /LBody
  floors, /RoleMap, XMP ``pdfuaid:part``, clickable right-aligned TOC page
  numbers, zero narrow-column short-reference orphan wraps, cover-page hygiene
  rejecting ``bilingual_complete``, min_CTM >= 0.74, 0 broken/file:// links,
  and canonical HTML input provenance.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import build_pdf, build_pdf_en, build_site_en, language_bars, portable_figure_report_checks
from scripts.manifest_utils import (
    authored_chapters,
    authored_exercise_docs,
    authored_figures,
    authored_labs,
    authored_micro_simulators,
    authored_research,
    exercise_doc_path,
    is_v3_active,
    load_manifest,
    quality_floors,
    valid_figure_host_dirs,
)
from scripts.quality_check import (
    ALL_TAG_RE,
    CAPSTONE_ANCHOR_RE,
    ECOSYSTEM_VALID_TABS,
    EXERCISE_ANCHOR_RE,
    EXERCISE_ID_SPLIT_RE,
    EXERCISE_PROMPT_ANCHOR_RE,
    HB_ANY_FIG_SVG_RE,
    HB_EN_SVG_RE,
    HB_ZH_SVG_RE,
    MD_ANY_FIG_SVG_RE,
    MD_EN_FIG_RE,
    MD_EN_SVG_RE,
    MD_ZH_FIG_RE,
    MD_ZH_SVG_RE,
    TAG_RE,
    UNCONVERTED_HB_ZH_FIG_PATH_RE,
    UNCONVERTED_ZH_FIG_PATH_RE,
    VALID_PDF_CHECK_MODES,
    _count_site_audio_tags,
    _is_v3_or_v4_active,
    active_pdf_volume_keys,
    build_denylist_regexes,
    check_handbook_and_ecosystem_anchors,
    check_labs,
    check_markdown_hygiene,
    collect_exercise_anchors,
    collect_handbook_anchors,
    effective_quality_floors,
    equation_tag_regex,
    extract_deep_link_anchors,
    extract_markdown_wav_links,
    extract_paper_figure_refs,
    is_registered_paper_svg,
    load_paper_figures_registry,
    mask_fenced_code,
    normalize_bilingual_wav_rel,
    pdf_volume_gates,
    pdf_volume_thresholds,
    resolve_pdf_mode,
    valid_ecosystem_tabs,
    validate_chapter_equation_tags,
    validate_chapter_exercise_anchors,
    validate_monotonic_equation_tags,
    validate_paper_figure_refs,
    verify_pdf_alias_sha256,
    verify_pdf_contract,
    verify_pdf_release_manifest,
    verify_site_contract,
    volume_pdf_filename_for_check,
    volume_slug_for_label,
)

EXPECTED_SITE_MIN_EQ_ANCHORS = quality_floors().get("min_equations") or 150
EXPECTED_PDF_MIN_PAGES = quality_floors().get("pdf_min_pages") or 320
EXPECTED_PDF_MIN_FORMULAS = quality_floors().get("pdf_min_formulas") or 2500
EXPECTED_PDF_MIN_LBODY = 500

CJK_RE = re.compile(r"[\u4e00-\u9fff]")
EN_MD_LINK_TARGET_RE = re.compile(r"\[[^\]]*\]\(\s*(?P<target>[^)\s]+)(?:\s+[\"'][^\"']*[\"'])?\s*\)")
EN_HTML_HREF_RE = re.compile(
    r"<\s*a\b[^>]*\bhref\s*=\s*(?:\"([^\"]+)\"|'([^']+)'|([^\s>]+))",
    re.IGNORECASE,
)
EN_INLINE_CODE_RE = re.compile(r"(`+)(?!`)(.*?)(?<!`)\1(?!`)", re.S)


def check_en_cross_language_links(
    path: Path,
    body_no_bar: str,
    display: str,
    errors: list[str],
    *,
    root: Path = ROOT,
) -> None:
    """Forbid EN docs (excluding top language bar) from linking to ZH-only peers:
    ecosystem/*.md (without _EN), workshops/README.md (without _EN), or
    codes/chapters/ch00/research/*.md (instead of research_en/).
    """
    masked = EN_INLINE_CODE_RE.sub(
        lambda m: "".join("\n" if ch == "\n" else " " for ch in m.group(0)),
        mask_fenced_code(body_no_bar),
    )
    root_resolved = root.resolve()
    for lineno, line in enumerate(masked.splitlines(), start=1):
        targets: list[str] = [m.group("target") for m in EN_MD_LINK_TARGET_RE.finditer(line)]
        for hm in EN_HTML_HREF_RE.finditer(line):
            href = hm.group(1) or hm.group(2) or hm.group(3) or ""
            if href:
                targets.append(href)
        for raw_target in targets:
            clean = raw_target.split("#", 1)[0].split("?", 1)[0].strip()
            if not clean or clean.startswith(("http://", "https://", "mailto:", "tel:", "javascript:")):
                continue
            try:
                resolved = (path.parent / clean).resolve(strict=False).relative_to(root_resolved).as_posix()
            except ValueError:
                continue
            if resolved.startswith("ecosystem/") and resolved.endswith(".md") and not resolved.endswith("_EN.md"):
                errors.append(
                    f"Cross-language ZH link in {display}:{lineno}: {raw_target!r} "
                    f"(EN docs must link to *_EN.md under ecosystem/)"
                )
            elif resolved == "workshops/README.md":
                errors.append(
                    f"Cross-language ZH link in {display}:{lineno}: {raw_target!r} "
                    f"(EN docs must link to workshops/README_EN.md)"
                )
            elif resolved.startswith("codes/chapters/ch00/research/") and resolved.endswith(".md"):
                errors.append(
                    f"Cross-language ZH link in {display}:{lineno}: {raw_target!r} "
                    f"(EN docs must link to codes/chapters/ch00/research_en/)"
                )


def check_language_bars(manifest: dict, errors: list[str]) -> int:
    floors = effective_quality_floors(manifest)
    doc_count = len(language_bars.pairs()) * 2
    if doc_count < floors["min_language_bar_docs"]:
        errors.append(
            f"Expected >= {floors['min_language_bar_docs']} bilingual language-bar documents, got {doc_count}"
        )
    errors.extend(language_bars.sync(check=True))
    return doc_count


def check_chapters_en(
    manifest: dict,
    errors: list[str],
    *,
    root: Path = ROOT,
    strict_deep_links: bool = True,
    deep_link_stats: dict[str, int] | None = None,
) -> tuple[int, int]:
    floors = effective_quality_floors(manifest)
    chapters = authored_chapters(manifest)
    exercise_docs = authored_exercise_docs(manifest)
    research = authored_research(manifest)
    figs = authored_figures(manifest)

    if len(chapters) < floors["min_chapters"]:
        errors.append(
            f"Expected >= {floors['min_chapters']} authored EN chapters in scripts/book_manifest.json, "
            f"got {len(chapters)}"
        )
    if len(research) < floors["min_research_handbooks"]:
        errors.append(
            f"Expected >= {floors['min_research_handbooks']} authored EN research handbooks in scripts/book_manifest.json, "
            f"got {len(research)}"
        )

    expected_ch_files = {ch["file"] for ch in chapters}
    actual_ch_files = {p.name for p in (root / "chapters_en").glob("*.md")}
    if actual_ch_files != expected_ch_files:
        missing = sorted(expected_ch_files - actual_ch_files)
        extra = sorted(actual_ch_files - expected_ch_files)
        errors.append(
            f"chapters_en/*.md inventory differs from scripts/book_manifest.json "
            f"(actual={len(actual_ch_files)}, expected={len(expected_ch_files)}, "
            f"missing={missing[:5]}, extra={extra[:5]})"
        )

    v3_active = _is_v3_or_v4_active(manifest)
    capstones_en_path = root / "exercises_en" / "capstones.md"
    if exercise_docs:
        exercises_en_dir = root / "exercises_en"
        expected_ex_files = {exercise_doc_path(doc, english=True, root=root).name for doc in exercise_docs}
        if v3_active and capstones_en_path.is_file():
            expected_ex_files.add("capstones.md")
        actual_ex_files = (
            {p.name for p in exercises_en_dir.glob("*.md") if p.name not in {"README.md", "README_EN.md"}}
            if exercises_en_dir.is_dir()
            else set()
        )
        if actual_ex_files != expected_ex_files:
            missing = sorted(expected_ex_files - actual_ex_files)
            extra = sorted(actual_ex_files - expected_ex_files)
            errors.append(
                f"exercises_en/*.md inventory differs from scripts/book_manifest.json "
                f"(actual={len(actual_ex_files)}, expected={len(expected_ex_files)}, "
                f"missing={missing[:5]}, extra={extra[:5]})"
            )

    research_en_dir = root / "codes" / "chapters" / "ch00" / "research_en"
    expected_rs_files = {hb["file"] for hb in research}
    actual_all_rs = {p.name for p in research_en_dir.glob("*.md")} if research_en_dir.is_dir() else set()
    if (actual_all_rs - {"README.md", "README_EN.md"}) != (expected_rs_files - {"README.md", "README_EN.md"}) or not expected_rs_files.issubset(actual_all_rs):
        missing = sorted(expected_rs_files - actual_all_rs)
        extra = sorted((actual_all_rs - {"README.md", "README_EN.md"}) - expected_rs_files)
        errors.append(
            f"codes/chapters/ch00/research_en/*.md inventory differs from scripts/book_manifest.json "
            f"(actual={len(actual_all_rs)}, missing={missing[:5]}, extra={extra[:5]})"
        )

    deny_arxiv_re, retired_re = build_denylist_regexes(manifest)
    en_hb_anchors = collect_handbook_anchors(research_en_dir, manifest)
    en_ex_anchors = collect_exercise_anchors(manifest, english=True, root=root)
    eco_tabs = valid_ecosystem_tabs(manifest)
    paper_registry = load_paper_figures_registry(root=root)
    v3_active = _is_v3_or_v4_active(manifest)
    active_tag_re = equation_tag_regex(manifest) if v3_active else TAG_RE
    hb_files = set(en_hb_anchors.keys())
    dl_errors: list[str] = []
    dl_totals = {
        "hb_bare": 0,
        "hb_invalid": 0,
        "hb_valid": 0,
        "eco_bare": 0,
        "eco_invalid": 0,
        "eco_valid": 0,
        "ex_bare": 0,
        "ex_invalid": 0,
        "ex_valid": 0,
        "parity_mismatches": 0,
    }

    def _audit_en_deep_links(
        en_path: Path,
        en_body: str,
        zh_path: Path,
        zh_body: str,
        display_path: str,
        *,
        require_exercise_fragment: bool = False,
    ) -> None:
        part = check_handbook_and_ecosystem_anchors(
            en_path,
            en_body,
            display_path,
            en_hb_anchors,
            dl_errors,
            valid_ecosystem_tabs=eco_tabs,
            ex_anchors=en_ex_anchors,
            require_exercise_fragment=require_exercise_fragment,
        )
        for k, v in part.items():
            dl_totals[k] = dl_totals.get(k, 0) + v
        en_seq = extract_deep_link_anchors(en_path, en_body, hb_files)
        zh_seq = extract_deep_link_anchors(zh_path, zh_body, hb_files) if zh_path.is_file() else []
        if en_seq != zh_seq:
            dl_totals["parity_mismatches"] += 1
            dl_errors.append(
                f"Deep-link anchor sequence mismatch vs ZH in {display_path}: "
                f"EN={len(en_seq)} vs ZH={len(zh_seq)}"
            )

    total_en_tags = 0
    seen_en_exercises: set[str] = set()
    seen_en_prompt_exercises: set[str] = set()
    total_en_exercises = 0
    en_anchors_by_prefix: dict[str, list[int]] = {}
    referenced_en_figs: set[str] = set()
    manifest_fig_names = {Path(f["file"]).name for f in figs}

    def _record_en_exercise_anchors(anchors: list[str], display: str) -> None:
        nonlocal total_en_exercises
        if not exercise_docs:
            validate_chapter_exercise_anchors(anchors, display, errors)
        for ex_id in anchors:
            total_en_exercises += 1
            if ex_id in seen_en_exercises:
                errors.append(f"Duplicate exercise anchor {ex_id!r} in {display}")
            seen_en_exercises.add(ex_id)
            m = EXERCISE_ID_SPLIT_RE.fullmatch(ex_id)
            if not m:
                if exercise_docs:
                    errors.append(f"Malformed exercise anchor {ex_id!r} in {display}")
                continue
            en_anchors_by_prefix.setdefault(m.group(1), []).append(int(m.group(2)))

    def _record_en_prompt_anchors(prompt_anchors: list[str], display: str) -> None:
        for q_id in prompt_anchors:
            if q_id in seen_en_prompt_exercises:
                errors.append(f"Duplicate Layer-1 exercise prompt anchor {q_id!r} in {display}")
            seen_en_prompt_exercises.add(q_id)

    for ch in chapters:
        path = root / "chapters_en" / ch["file"]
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

        zh_path = root / "chapters" / ch["file"]
        zh_text = zh_path.read_text(encoding="utf-8") if zh_path.is_file() else ""

        # Exact ZH == EN \tag parity (both monotonic \tag{c-k[sub]} / \tag{10a-k} and all \tag{...})
        zh_num_tags = [(m.group(1), int(m.group(2)), m.group(3)) for m in active_tag_re.finditer(zh_text)]
        en_num_tags = [(m.group(1), int(m.group(2)), m.group(3)) for m in active_tag_re.finditer(text)]
        validate_chapter_equation_tags(text, en_num_tags, display, errors, manifest=manifest)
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
        total_en_tags += len(en_num_tags)

        # Exact ZH == EN <a id="eXX-YY"></a> exercise anchor parity + Layer-1 q-eXX-YY prompt anchor parity
        zh_ex = EXERCISE_ANCHOR_RE.findall(zh_text)
        en_ex = EXERCISE_ANCHOR_RE.findall(text)
        if en_ex != zh_ex:
            errors.append(
                f"Exercise anchor mismatch vs ZH in {display}: EN={len(en_ex)} vs ZH={len(zh_ex)}"
            )
        _record_en_exercise_anchors(en_ex, display)

        zh_prompt_ex = EXERCISE_PROMPT_ANCHOR_RE.findall(zh_text)
        en_prompt_ex = EXERCISE_PROMPT_ANCHOR_RE.findall(text)
        if (zh_prompt_ex or en_prompt_ex) and en_prompt_ex != zh_prompt_ex:
            errors.append(
                f"Layer-1 exercise prompt anchor q-eXX-YY mismatch vs ZH in {display}: "
                f"EN={len(en_prompt_ex)} vs ZH={len(zh_prompt_ex)}"
            )
        _record_en_prompt_anchors(en_prompt_ex, display)

        # Allow shared ../figures/papers/ via negative lookahead while rejecting ../figures/<non-papers>
        if UNCONVERTED_ZH_FIG_PATH_RE.search(body_no_bar):
            errors.append(
                f"Unconverted ../figures/ path (must use ../figures_en/, except shared ../figures/papers/) in {display}"
            )

        # Exact ZH == EN per-chapter figure, shared PF-* paper figure, SVG allowlist, & inline audio (.wav/.ogg) parity
        zh_figs = MD_ZH_FIG_RE.findall(zh_text)
        en_figs = MD_EN_FIG_RE.findall(body_no_bar)
        referenced_en_figs.update(en_figs)
        if en_figs != zh_figs:
            errors.append(
                f"Embedded figure mismatch vs ZH in {display}: EN={len(en_figs)} vs ZH={len(zh_figs)}"
            )

        en_masked = mask_fenced_code(body_no_bar)
        zh_pfs = extract_paper_figure_refs(zh_text)
        en_pfs = validate_paper_figure_refs(en_masked, display, paper_registry, errors, root=root)
        if (zh_pfs or en_pfs) and en_pfs != zh_pfs:
            errors.append(
                f"Shared paper figure PF-* mismatch vs ZH in {display}: EN={en_pfs} vs ZH={zh_pfs}"
            )

        for svg_ref in MD_ANY_FIG_SVG_RE.findall(en_masked):
            if MD_EN_SVG_RE.fullmatch(svg_ref):
                continue
            ok_paper_svg, paper_svg_err = is_registered_paper_svg(
                svg_ref, paper_registry, root=root
            )
            if ok_paper_svg:
                continue
            if paper_svg_err is not None:
                errors.append(f"Invalid paper SVG in {display}: {paper_svg_err} ({svg_ref!r})")
            else:
                errors.append(
                    f"Non-allowlisted EN SVG figure path (must use ../figures_en/svg/*.svg or registered ../figures/papers/*.svg) "
                    f"in {display}: {svg_ref!r}"
                )
        zh_svgs = MD_ZH_SVG_RE.findall(mask_fenced_code(zh_text))
        en_svgs = MD_EN_SVG_RE.findall(en_masked)
        if en_svgs != zh_svgs:
            errors.append(
                f"Embedded SVG mismatch vs ZH in {display}: EN={len(en_svgs)} vs ZH={len(zh_svgs)}"
            )

        zh_wavs = extract_markdown_wav_links(zh_path, zh_text, root=root) if zh_path.is_file() else []
        en_wavs = extract_markdown_wav_links(path, body_no_bar, root=root)
        zh_wavs_norm = [normalize_bilingual_wav_rel(w) for w in zh_wavs]
        en_wavs_norm = [normalize_bilingual_wav_rel(w) for w in en_wavs]
        if en_wavs_norm != zh_wavs_norm:
            errors.append(
                f"Embedded audio link (.wav/.ogg) mismatch vs ZH in {display}: EN={len(en_wavs)} vs ZH={len(zh_wavs)}"
            )

        check_markdown_hygiene(path, body_no_bar, display, deny_arxiv_re, retired_re, errors)
        check_en_cross_language_links(path, body_no_bar, display, errors, root=root)
        _audit_en_deep_links(
            path,
            body_no_bar,
            zh_path,
            zh_text,
            display,
            require_exercise_fragment=bool(en_prompt_ex) or v3_active,
        )

    for ex_doc in exercise_docs:
        path = exercise_doc_path(ex_doc, english=True, root=root)
        display = path.relative_to(root).as_posix() if path.is_relative_to(root) else str(path)
        if not path.is_file():
            errors.append(f"Missing English exercise book: {display}")
            continue
        text = path.read_text(encoding="utf-8")
        body_no_bar = language_bars.strip_language_bar(text)
        cjk_hits = CJK_RE.findall(body_no_bar)
        if cjk_hits:
            errors.append(
                f"Stray CJK characters ({len(cjk_hits)}) in {display}: {''.join(cjk_hits[:12])!r}"
            )
        zh_path = exercise_doc_path(ex_doc, english=False, root=root)
        zh_text = zh_path.read_text(encoding="utf-8") if zh_path.is_file() else ""
        en_num_tags = [(m.group(1), int(m.group(2)), m.group(3)) for m in active_tag_re.finditer(text)]
        validate_chapter_equation_tags(text, en_num_tags, display, errors, manifest=manifest)
        total_en_tags += len(en_num_tags)
        zh_ex = EXERCISE_ANCHOR_RE.findall(zh_text)
        en_ex = EXERCISE_ANCHOR_RE.findall(text)
        if en_ex != zh_ex:
            errors.append(
                f"Exercise anchor mismatch vs ZH in {display}: EN={len(en_ex)} vs ZH={len(zh_ex)}"
            )
        _record_en_exercise_anchors(en_ex, display)
        if UNCONVERTED_ZH_FIG_PATH_RE.search(body_no_bar):
            errors.append(
                f"Unconverted ../figures/ path (must use ../figures_en/, except shared ../figures/papers/) in {display}"
            )
        en_ex_masked = mask_fenced_code(body_no_bar)
        zh_ex_pfs = extract_paper_figure_refs(zh_text)
        en_ex_pfs = validate_paper_figure_refs(en_ex_masked, display, paper_registry, errors, root=root)
        if (zh_ex_pfs or en_ex_pfs) and en_ex_pfs != zh_ex_pfs:
            errors.append(
                f"Shared paper figure PF-* mismatch vs ZH in {display}: EN={en_ex_pfs} vs ZH={zh_ex_pfs}"
            )
        referenced_en_figs.update(MD_EN_FIG_RE.findall(body_no_bar))
        check_markdown_hygiene(path, body_no_bar, display, deny_arxiv_re, retired_re, errors)
        check_en_cross_language_links(path, body_no_bar, display, errors, root=root)
        _audit_en_deep_links(path, body_no_bar, zh_path, zh_text, display)

    # Validate standalone exercises_en/capstones.md in v3 (anchor parity, zero CJK, hygiene).
    if v3_active and capstones_en_path.is_file():
        en_ex_paths = {exercise_doc_path(d, english=True, root=root).resolve() for d in exercise_docs}
        cap_en_text = capstones_en_path.read_text(encoding="utf-8")
        cap_en_body = language_bars.strip_language_bar(cap_en_text)
        cap_zh_path = root / "exercises" / "capstones.md"
        cap_zh_text = cap_zh_path.read_text(encoding="utf-8") if cap_zh_path.is_file() else ""
        en_caps = CAPSTONE_ANCHOR_RE.findall(cap_en_text)
        zh_caps = CAPSTONE_ANCHOR_RE.findall(cap_zh_text)
        if en_caps != zh_caps:
            errors.append(
                f"Capstone anchor mismatch vs ZH in exercises_en/capstones.md: EN={len(en_caps)} vs ZH={len(zh_caps)}"
            )
        min_caps = int(floors.get("min_capstones", 0))
        if min_caps and len(set(en_caps)) < min_caps:
            errors.append(
                f"Expected >= {min_caps} unique cap-XX anchors in exercises_en/capstones.md, got {len(set(en_caps))}"
            )
        if capstones_en_path.resolve() not in en_ex_paths:
            cap_display = "exercises_en/capstones.md"
            cap_en_tags = [(m.group(1), int(m.group(2)), m.group(3)) for m in active_tag_re.finditer(cap_en_text)]
            validate_chapter_equation_tags(cap_en_text, cap_en_tags, cap_display, errors, manifest=manifest)
            total_en_tags += len(cap_en_tags)
            cap_cjk = CJK_RE.findall(cap_en_body)
            if cap_cjk:
                errors.append(
                    f"Stray CJK characters ({len(cap_cjk)}) in {cap_display}: {''.join(cap_cjk[:12])!r}"
                )
            if UNCONVERTED_ZH_FIG_PATH_RE.search(cap_en_body):
                errors.append(
                    f"Unconverted ../figures/ path (must use ../figures_en/, except shared ../figures/papers/) in {cap_display}"
                )
            referenced_en_figs.update(MD_EN_FIG_RE.findall(cap_en_body))
            validate_paper_figure_refs(
                mask_fenced_code(cap_en_body), cap_display, paper_registry, errors, root=root
            )
            check_markdown_hygiene(capstones_en_path, cap_en_body, cap_display, deny_arxiv_re, retired_re, errors)
            check_en_cross_language_links(capstones_en_path, cap_en_body, cap_display, errors, root=root)
            _audit_en_deep_links(capstones_en_path, cap_en_body, cap_zh_path, cap_zh_text, cap_display)

    # Scan additional valid EN figure host dirs (e.g. docs/extensions/*_EN.md, ecosystem/*_EN.md).
    for host_rel in valid_figure_host_dirs(manifest):
        if host_rel in {"chapters/", "exercises/"}:
            continue
        host_dir = root / host_rel.rstrip("/")
        if not host_dir.is_dir():
            continue
        for extra_en in sorted(host_dir.glob("*_EN.md")):
            extra_text = extra_en.read_text(encoding="utf-8")
            extra_body = language_bars.strip_language_bar(extra_text)
            extra_display = extra_en.relative_to(root).as_posix()
            if UNCONVERTED_ZH_FIG_PATH_RE.search(extra_body):
                errors.append(
                    f"Unconverted ../figures/ path (must use ../figures_en/, except shared ../figures/papers/) in {extra_display}"
                )
            referenced_en_figs.update(MD_EN_FIG_RE.findall(extra_body))
            zh_peer = extra_en.with_name(extra_en.name[: -len("_EN.md")] + ".md")
            zh_peer_text = zh_peer.read_text(encoding="utf-8") if zh_peer.is_file() else ""
            zh_extra_pfs = extract_paper_figure_refs(zh_peer_text)
            en_extra_pfs = validate_paper_figure_refs(
                mask_fenced_code(extra_body), extra_display, paper_registry, errors, root=root
            )
            check_en_cross_language_links(extra_en, extra_body, extra_display, errors, root=root)
            if (zh_extra_pfs or en_extra_pfs) and en_extra_pfs != zh_extra_pfs:
                errors.append(
                    f"Shared paper figure PF-* mismatch vs ZH in {extra_display}: EN={en_extra_pfs} vs ZH={zh_extra_pfs}"
                )

    if exercise_docs:
        for prefix, nums in sorted(en_anchors_by_prefix.items()):
            expected_nums = list(range(1, len(nums) + 1))
            if sorted(nums) != expected_nums:
                errors.append(
                    f"Non-monotonic exercise anchor numbering across chapters_en/+exercises_en/ for prefix e{prefix}-*: "
                    f"expected 1..{len(nums)}, got {sorted(nums)}"
                )

    unregistered_figs = sorted(referenced_en_figs - manifest_fig_names)
    orphaned_figs = sorted(manifest_fig_names - referenced_en_figs)
    if unregistered_figs or orphaned_figs:
        errors.append(
            f"EN chapter figure coverage mismatch vs scripts/book_manifest.json "
            f"(unregistered={unregistered_figs[:5]}, orphaned={orphaned_figs[:5]})"
        )

    scope_label = "chapters_en/ + exercises_en/" if exercise_docs else "chapters_en/"
    if total_en_tags < floors["min_equations"]:
        errors.append(
            f"Expected >= {floors['min_equations']} total \\tag equations across {scope_label}, got {total_en_tags}"
        )
    if total_en_exercises < floors["min_exercises"] or len(seen_en_exercises) != total_en_exercises:
        errors.append(
            f"Expected >= {floors['min_exercises']} unique exercise anchors across {scope_label}, "
            f"got total={total_en_exercises}, unique={len(seen_en_exercises)}"
        )

    zh_research_dir = root / "codes" / "chapters" / "ch00" / "research"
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
        hb_masked = mask_fenced_code(hb_body)
        if UNCONVERTED_HB_ZH_FIG_PATH_RE.search(hb_masked):
            errors.append(
                f"Unconverted ../../../../figures/ path (must use ../../../../figures_en/, except shared figures/papers/) in {display}"
            )
        zh_hb_path = zh_research_dir / hb["file"]
        zh_hb_text = zh_hb_path.read_text(encoding="utf-8") if zh_hb_path.is_file() else ""
        zh_hb_pfs = extract_paper_figure_refs(zh_hb_text)
        en_hb_pfs = validate_paper_figure_refs(hb_masked, display, paper_registry, errors, root=root)
        if (zh_hb_pfs or en_hb_pfs) and en_hb_pfs != zh_hb_pfs:
            errors.append(
                f"Shared paper figure PF-* mismatch vs ZH in {display}: EN={en_hb_pfs} vs ZH={zh_hb_pfs}"
            )
        for svg_ref in HB_ANY_FIG_SVG_RE.findall(hb_masked):
            m_svg = HB_EN_SVG_RE.fullmatch(svg_ref)
            if m_svg:
                svg_file = root / "figures_en" / "svg" / m_svg.group(1)
                if not svg_file.is_file():
                    errors.append(
                        f"Missing EN handbook SVG asset on disk for {display}: figures_en/svg/{m_svg.group(1)}"
                    )
                continue
            ok_paper_svg, paper_svg_err = is_registered_paper_svg(
                svg_ref, paper_registry, root=root
            )
            if ok_paper_svg:
                continue
            if paper_svg_err is not None:
                errors.append(f"Invalid paper SVG in {display}: {paper_svg_err} ({svg_ref!r})")
            else:
                errors.append(
                    f"Non-allowlisted EN handbook SVG path (must use ../../../../figures_en/svg/*.svg or registered figures/papers/*.svg) "
                    f"in {display}: {svg_ref!r}"
                )
        zh_hb_svgs = HB_ZH_SVG_RE.findall(mask_fenced_code(zh_hb_text))
        en_hb_svgs = HB_EN_SVG_RE.findall(hb_masked)
        if en_hb_svgs != zh_hb_svgs:
            errors.append(
                f"Embedded handbook SVG mismatch vs ZH in {display}: "
                f"EN={en_hb_svgs} vs ZH={zh_hb_svgs}"
            )
        check_markdown_hygiene(hb_path, hb_body, display, deny_arxiv_re, retired_re, errors)
        check_en_cross_language_links(hb_path, hb_body, display, errors, root=root)
        _audit_en_deep_links(hb_path, hb_body, zh_hb_path, zh_hb_text, display)

    if deep_link_stats is not None:
        deep_link_stats.update(dl_totals)
    if strict_deep_links:
        errors.extend(dl_errors)

    return total_en_exercises, total_en_tags


def check_figures_en(manifest: dict, errors: list[str], *, root: Path = ROOT) -> None:
    floors = effective_quality_floors(manifest)
    figs = authored_figures(manifest)
    if len(figs) < floors["min_figures"]:
        errors.append(
            f"Expected >= {floors['min_figures']} authored figures in scripts/book_manifest.json, got {len(figs)}"
        )
    portable_figure_report_checks.check_portable_figure_reports(errors, root=root, check_en=True)


def check_site_en(manifest: dict, errors: list[str], *, root: Path = ROOT) -> None:
    expected_digest = build_site_en.site_en_source_digest(manifest)
    floors = effective_quality_floors(manifest)
    verify_site_contract(
        root / "site_en",
        manifest,
        expected_digest,
        errors,
        chapters_md_dir=root / "chapters_en",
        peer_site_dir=root / "site",
        expected_min_eq_anchors=floors["min_equations"],
        check_audio_wav_inventory=False,
        root=root,
    )


def check_pdf_en(
    manifest: dict,
    errors: list[str],
    *,
    pdf_path: Path | None = None,
    volume: str = build_pdf.DEFAULT_PDF_VOLUME,
    pdf_mode: str = "auto",
    allow_baseline_pdf_digest_drift: bool = False,
    root: Path = ROOT,
) -> None:
    if pdf_path is not None:
        gates = pdf_volume_gates(manifest, volume)
        verify_pdf_contract(
            pdf_path,
            manifest,
            errors,
            expected_lang="en-US",
            expected_font_size=15.5,
            expected_min_pages=int(gates["min_pages"]),
            expected_min_formulas=int(gates["min_formulas"]),
            expected_min_lbody=int(gates.get("min_lbody", EXPECTED_PDF_MIN_LBODY)),
            expected_max_pages=int(gates["max_pages"]) if "max_pages" in gates else None,
            expected_max_bytes=int(gates["max_bytes"]) if "max_bytes" in gates else None,
            expected_min_ctm=float(gates.get("min_ctm", 0.74)),
            expected_min_bookmarks=int(gates["min_bookmarks"]) if "min_bookmarks" in gates else None,
            allow_baseline_pdf_digest_drift=allow_baseline_pdf_digest_drift,
            pdf_manifest_path=Path(root) / "dist" / "PDF_MANIFEST.json",
            html_builder=lambda d, v=volume: build_pdf_en.build_combined_html_en(d, manifest, volume=v),
            digest_fn=lambda v=volume: build_pdf_en.pdf_en_source_digest(manifest, volume=v),
            label=f"EN PDF ({volume})",
            volume=volume,
        )
        return

    resolved_mode = resolve_pdf_mode(manifest, pdf_mode)
    if resolved_mode == "release-manifest":
        verify_pdf_release_manifest(manifest, errors, english=True, root=root)
        return

    dist_dir = Path(root) / "dist"
    active_vols = active_pdf_volume_keys(manifest)
    for vol in active_vols:
        vol_pdf = dist_dir / volume_pdf_filename_for_check(manifest, vol, english=True)
        gates = pdf_volume_gates(manifest, vol)
        vol_slug = volume_slug_for_label(manifest, vol)
        verify_pdf_contract(
            vol_pdf,
            manifest,
            errors,
            expected_lang="en-US",
            expected_font_size=15.5,
            expected_min_pages=int(gates["min_pages"]),
            expected_min_formulas=int(gates["min_formulas"]),
            expected_min_lbody=int(gates.get("min_lbody", EXPECTED_PDF_MIN_LBODY)),
            expected_max_pages=int(gates["max_pages"]) if "max_pages" in gates else None,
            expected_max_bytes=int(gates["max_bytes"]) if "max_bytes" in gates else None,
            expected_min_ctm=float(gates.get("min_ctm", 0.74)),
            expected_min_bookmarks=int(gates["min_bookmarks"]) if "min_bookmarks" in gates else None,
            allow_baseline_pdf_digest_drift=allow_baseline_pdf_digest_drift,
            pdf_manifest_path=dist_dir / "PDF_MANIFEST.json",
            html_builder=lambda d, v=vol: build_pdf_en.build_combined_html_en(d, manifest, volume=v),
            digest_fn=lambda v=vol: build_pdf_en.pdf_en_source_digest(manifest, volume=v),
            label=f"EN PDF ({vol_slug})",
            volume=vol,
        )

    if "vol1_core" in active_vols and manifest.get("pdf_filename_en"):
        alias_pdf = dist_dir / manifest["pdf_filename_en"]
        vol1_pdf = dist_dir / volume_pdf_filename_for_check(manifest, "vol1_core", english=True)
        verify_pdf_alias_sha256(alias_pdf, vol1_pdf, errors, label="EN PDF")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="English-edition publication quality gate for omni-language-model-tutorial."
    )
    parser.add_argument(
        "--strict-deep-links",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Fail on bare/invalid #sec-*/#ws-* handbook links, ecosystem.html #tab-* links, or ZH!=EN anchor parity (default: enabled; pass --no-strict-deep-links to audit only).",
    )
    parser.add_argument(
        "--chapters-only",
        action="store_true",
        help="Run only language bars and EN chapter/exercise/handbook checks (skip figures/labs/site/PDF).",
    )
    parser.add_argument(
        "--pdf-mode",
        choices=VALID_PDF_CHECK_MODES,
        default="auto",
        help="PDF verification mode: auto (read manifest pdf_delivery_mode), local (inspect local dist/ PDFs), or release-manifest (validate dist/PDF_MANIFEST.json schema, SHA-256/bytes or Release URLs).",
    )
    parser.add_argument(
        "--allow-baseline-pdf-digest-drift",
        action="store_true",
        default=False,
        help="In local PDF mode, skip /SourceDigest & /HTMLInputSHA256 provenance comparison ONLY when dist/PDF_MANIFEST.json matches the local PDF bytes and SHA-256 exactly (still enforces pages, formulas, CTM, Kangxi radicals, and PDF/UA-1 tags).",
    )
    args = parser.parse_args(argv)

    manifest = load_manifest()
    errors: list[str] = []
    bar_docs = check_language_bars(manifest, errors)
    deep_link_stats: dict[str, int] = {}
    total_en_exercises, total_en_tags = check_chapters_en(
        manifest,
        errors,
        strict_deep_links=args.strict_deep_links,
        deep_link_stats=deep_link_stats,
    )
    resolved_pdf_mode = resolve_pdf_mode(manifest, args.pdf_mode)
    if not args.chapters_only:
        check_figures_en(manifest, errors)
        check_labs(manifest, errors)
        check_site_en(manifest, errors)
        check_pdf_en(
            manifest,
            errors,
            pdf_mode=args.pdf_mode,
            allow_baseline_pdf_digest_drift=args.allow_baseline_pdf_digest_drift,
        )

    dl_mode = "STRICT" if args.strict_deep_links else "AUDIT"
    print(
        f"[deep-links-en:{dl_mode}] HB(valid={deep_link_stats.get('hb_valid', 0)}, "
        f"bare={deep_link_stats.get('hb_bare', 0)}, invalid={deep_link_stats.get('hb_invalid', 0)}) | "
        f"ecosystem(valid={deep_link_stats.get('eco_valid', 0)}, "
        f"bare={deep_link_stats.get('eco_bare', 0)}, invalid={deep_link_stats.get('eco_invalid', 0)}) | "
        f"exercises(valid={deep_link_stats.get('ex_valid', 0)}, "
        f"bare={deep_link_stats.get('ex_bare', 0)}, invalid={deep_link_stats.get('ex_invalid', 0)}) | "
        f"parity_mismatches={deep_link_stats.get('parity_mismatches', 0)}"
    )

    if errors:
        print(f"=== ENGLISH QUALITY CHECK FAILED ({len(errors)} issue(s)) ===", file=sys.stderr)
        for err in errors:
            print(f"  [FAIL] {err}", file=sys.stderr)
        return 1

    if args.chapters_only:
        print(
            f"ENGLISH QUALITY CHECK PASSED (--chapters-only): {bar_docs} language-bar docs, "
            f"{len(authored_chapters(manifest))} EN chapters, {len(authored_research(manifest))} EN handbooks, "
            f"{total_en_exercises} exercises, {total_en_tags} equation tags verified."
        )
        return 0

    site_en_audio_total, _ = _count_site_audio_tags(ROOT / "site_en")
    vol_count = len(active_pdf_volume_keys(manifest))
    pdf_summary = (
        f"dist/PDF_MANIFEST.json ({resolved_pdf_mode})"
        if resolved_pdf_mode == "release-manifest"
        else f"{vol_count}-volume EN PDFs ({resolved_pdf_mode})"
    )
    print(
        f"ENGLISH QUALITY CHECK PASSED: {bar_docs} language-bar docs, "
        f"{len(authored_chapters(manifest))} EN chapters, {len(authored_research(manifest))} EN handbooks, "
        f"{len(authored_figures(manifest))} EN figures & {len(portable_figure_report_checks.QUANT_CONTRACTS)} reports, "
        f"{len(authored_labs(manifest))} labs + {len(authored_micro_simulators(manifest))} sims, "
        f"{total_en_exercises} exercises, {total_en_tags} equation tags, {site_en_audio_total} site_en players, "
        f"site_en/ & {pdf_summary} verified."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
