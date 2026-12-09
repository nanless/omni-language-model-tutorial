#!/usr/bin/env python3
"""Publication quality gate for omni-language-model-tutorial (Chinese edition).

Independent hardcoded-baseline verifier covering:
- 25 authored chapters & 8 research handbooks (monotonic \\tag{c-k}, total
  \\tag equations, 339 unique exercise anchors, blockquote/table math hygiene,
  relative links, 21 denylisted arXiv IDs, and 6 retired acronyms)
- 158 ZH PNG figures & 91 strict JSON numerical reports via
  ``scripts.portable_figure_report_checks``
- 6 offline interactive browser labs (zero autoplay, zero external CDN URLs)
- ``SOURCES.lock.json`` (247 entries, 247 pinned 40-hex SHAs) & ``fetch_upstreams.py``
- 112 audio WAVs & static ``site/`` HTML accessibility/offline/anchor contracts
- Tagged PDF/UA monograph ``dist/omni-lm-tutorial.pdf`` structure, CTM scale,
  links, bookmarks, cover-page hygiene, XMP ``pdfuaid:part``, and canonical
  HTML input provenance.
"""
from __future__ import annotations

from html.parser import HTMLParser
from pathlib import Path
import re
import sys
from typing import Callable
from urllib.parse import urlsplit

from pypdf import PdfReader
from pypdf.generic import BooleanObject

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from codes.chapters.ch00.io_contracts import strict_json_loads
from scripts import build_pdf, build_site, portable_figure_report_checks
from scripts.build_markdown_helpers import (
    _inside_sorted_ranges,
    _math_ranges,
    _merge_ranges,
    code_block_ranges,
)
from scripts.manifest_utils import (
    authored_chapters,
    authored_figures,
    authored_labs,
    authored_research,
    load_manifest,
)
from scripts.pdf_input_identity import verify_pdf_input_metadata

# ---------------------------------------------------------------------------
# Hardcoded Publication Baselines (NEVER derived solely from globs/manifests)
# ---------------------------------------------------------------------------

EXPECTED_CHAPTERS = 25
EXPECTED_RESEARCH = 8
EXPECTED_FIGURES = 158
EXPECTED_FIGURE_IDS: frozenset[str] = frozenset(
    {*(f"fig-{i}" for i in range(155)), "fig-57b", "fig-80b", "fig-82b"}
)
EXPECTED_LABS = 6
EXPECTED_AUDIO_WAVS = 112
EXPECTED_EXERCISES = 339
EXPECTED_EQUATIONS = 559
EXPECTED_SITE_AUDIO_TAGS = 153
EXPECTED_SITE_MIN_EQ_ANCHORS = 500
EXPECTED_PDF_MIN_PAGES = 500
EXPECTED_PDF_MIN_FORMULAS = 15000
EXPECTED_PDF_MIN_LBODY = 500
EXPECTED_LOCKFILE_TOTAL = 247
EXPECTED_LOCKFILE_MIN_PINNED = 247

DENYLISTED_ARXIV_IDS: tuple[str, ...] = (
    "1906.06735",
    "1909.06249",
    "1911.01262",
    "2111.09348",
    "2309.06824",
    "2309.10185",
    "2310.17577",
    "2401.16247",
    "2404.09839",
    "2406.14606",
    "2409.15258",
    "2410.18558",
    "2502.03613",
    "2502.17515",
    "2503.01799",
    "2505.11581",
    "2509.04499",
    "2601.11659",
    "2606.13477",
    "2609.11919",
    "2610.07823",
)
RETIRED_ACRONYMS: tuple[str, ...] = (
    "AudioSafe",
    "SafetyBench-Audio",
    "LongAudioBench",
    "ComplexBench-Audio",
    "AudioToolBench",
    "FLEURS-ST",
)
FORBIDDEN_CDN_SUBSTRINGS: tuple[str, ...] = (
    "https://cdn.",
    "unpkg.com",
    "jsdelivr.net",
    "fonts.googleapis.com",
    "cdnjs.cloudflare.com",
)
LOCKFILE_REQUIRED_TEXT_FIELDS: tuple[str, ...] = (
    "id",
    "category",
    "name",
    "org",
    "url",
    "code_license",
    "weight_license",
    "license_tier",
    "fetch_status",
    "commit_verified_date",
)

TAG_RE = re.compile(r"\\tag\{(\d+[a-z]?)-(\d+)\}")
ALL_TAG_RE = re.compile(r"\\tag\{([^}]+)\}")
EXERCISE_ANCHOR_RE = re.compile(r'<a\s+id="(e\d{2}[a-z]?-\d{2})"[^>]*></a>')
MD_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)\)")
AUTOPLAY_ATTR_RE = re.compile(r"<(?:audio|video)\b[^>]*\bautoplay\b", re.I)
FULL_GIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
TOC_SUB_RAW_RE = re.compile(r'<ul\b[^>]*class="[^"]*\btoc-sub\b[^"]*"[^>]*>.*?</ul>', re.S | re.I)
DOUBLE_ESCAPED_ENTITY_RE = re.compile(r"&amp;(?:amp|lt|gt|quot|#\d+|#x[0-9a-fA-F]+);")
LITERAL_ENTITY_RE = re.compile(r"&(?:amp|lt|gt);")


# ---------------------------------------------------------------------------
# Shared Markdown, HTML, and PDF Verification Helpers (reused by EN gate)
# ---------------------------------------------------------------------------


def mask_fenced_code(text: str) -> str:
    """Replace non-newline characters inside fenced/<pre>/<code> blocks with spaces."""
    ranges = code_block_ranges(text)
    if not ranges:
        return text
    chars = list(text)
    for start, end in ranges:
        for idx in range(start, end):
            if chars[idx] not in ("\n", "\r"):
                chars[idx] = " "
    return "".join(chars)


def build_denylist_regexes(manifest: dict) -> tuple[re.Pattern[str], re.Pattern[str]]:
    """Combine hardcoded publication denylists with manifest entries."""
    deny_ids = sorted(set(DENYLISTED_ARXIV_IDS) | set(manifest.get("denylisted_arxiv_ids", [])))
    retired = sorted(set(RETIRED_ACRONYMS) | set(manifest.get("retired_acronyms", [])))
    return (
        re.compile(r"\b(?:" + "|".join(re.escape(item) for item in deny_ids) + r")\b"),
        re.compile(r"\b(?:" + "|".join(re.escape(item) for item in retired) + r")\b"),
    )


def find_collapsed_blockquote_bullets(masked_text: str) -> list[tuple[int, str]]:
    """Detect ``> prose`` immediately followed by ``> - item`` without a blank ``>`` line."""
    lines = masked_text.splitlines()
    hits: list[tuple[int, str]] = []
    for idx in range(1, len(lines)):
        prev_l = lines[idx - 1]
        cur_l = lines[idx]
        if (
            prev_l.startswith(">")
            and prev_l[1:].strip()
            and not re.match(r"^>\s*(?:[-*+]|\d+\.)\s+", prev_l)
            and re.match(r"^>\s*[-*+]\s+\S", cur_l)
        ):
            hits.append((idx + 1, cur_l.strip()[:80]))
    return hits


def find_unescaped_table_math_pipes(masked_text: str) -> list[tuple[int, str]]:
    """Detect unescaped ``|`` inside LaTeX math spans on Markdown table lines."""
    hits: list[tuple[int, str]] = []
    for lineno, line in enumerate(masked_text.splitlines(), 1):
        stripped = line.strip()
        if not (stripped.startswith("|") and stripped.endswith("|")) or "$" not in stripped:
            continue
        no_inline_code = re.sub(r"`[^`]*`", lambda m: " " * len(m.group(0)), stripped)
        for start, end in _math_ranges(no_inline_code):
            span = no_inline_code[start:end]
            if re.search(r"(?<!\\)\|", span):
                hits.append((lineno, span[:80]))
    return hits


def check_markdown_relative_links(path: Path, text: str, display_path: str, errors: list[str]) -> None:
    """Verify every non-code relative Markdown link resolves on disk."""
    ranges = _merge_ranges(code_block_ranges(text))
    starts = [a for a, _ in ranges]
    ends = [b for _, b in ranges]
    for match in MD_LINK_RE.finditer(text):
        if _inside_sorted_ranges(starts, ends, match.start()):
            continue
        target = match.group(1)
        if target.startswith(("http://", "https://", "mailto:", "#")):
            continue
        rel_path = urlsplit(target).path
        if not rel_path:
            continue
        resolved = (path.parent / rel_path).resolve()
        if not resolved.exists():
            errors.append(f"Broken relative link in {display_path}: {target}")


def check_markdown_hygiene(
    path: Path,
    text: str,
    display_path: str,
    deny_arxiv_re: re.Pattern[str],
    retired_re: re.Pattern[str],
    errors: list[str],
) -> None:
    """Enforce blockquote bullets, table math pipes, relative links, and denylists."""
    masked = mask_fenced_code(text)
    bq_hits = find_collapsed_blockquote_bullets(masked)
    if bq_hits:
        lineno, snippet = bq_hits[0]
        errors.append(
            f"Collapsed blockquote bullet list ({len(bq_hits)}) in {display_path}:{lineno}: {snippet!r}"
        )
    pipe_hits = find_unescaped_table_math_pipes(masked)
    if pipe_hits:
        lineno, snippet = pipe_hits[0]
        errors.append(
            f"Unescaped '|' inside table math ({len(pipe_hits)}) in {display_path}:{lineno}: {snippet!r}"
        )
    check_markdown_relative_links(path, text, display_path, errors)
    for m in deny_arxiv_re.finditer(masked):
        errors.append(f"Denylisted arXiv ID {m.group(0)!r} in {display_path}")
    for m in retired_re.finditer(masked):
        errors.append(f"Retired acronym {m.group(0)!r} in {display_path}")


class SiteDomInspector(HTMLParser):
    """Parse real HTML elements across a static site page (skipping script/style/code)."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_stack: list[str] = []
        self._in_toc_sub_depth = 0
        self._in_thead_depth = 0
        self.toc_sub_texts: list[str] = []
        self.main_content_ids = 0
        self.skip_links: list[str] = []
        self.sidebar_drawers = 0
        self.audio_tags: list[dict[str, str | None]] = []
        self.autoplay_elements: list[str] = []
        self.external_asset_urls: list[tuple[str, str]] = []
        self.exercise_ids: set[str] = set()
        self.figure_ids: set[str] = set()
        self.equation_ids: set[str] = set()
        self.table_wraps = 0
        self.tables = 0
        self.th_scope_col = 0
        self.thead_th_without_scope = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        attr_map = {k.lower(): v for k, v in attrs}

        # Check external asset URLs even on <script src=...> / <link href=...>
        if not self._skip_stack:
            if t in {"script", "img", "audio", "video", "source", "iframe"}:
                src = (attr_map.get("src") or "").strip()
                if src.startswith(("http://", "https://", "//")):
                    self.external_asset_urls.append((t, src))
            if t == "link":
                href = (attr_map.get("href") or "").strip()
                if href.startswith(("http://", "https://", "//")):
                    self.external_asset_urls.append((t, href))

        if self._skip_stack:
            if t in {"script", "style", "pre", "code"}:
                self._skip_stack.append(t)
            return
        if t in {"script", "style", "pre", "code"}:
            self._skip_stack.append(t)
            return

        cls_tokens = set((attr_map.get("class") or "").split())
        elem_id = attr_map.get("id") or ""

        if elem_id == "main-content":
            self.main_content_ids += 1
        if re.fullmatch(r"e\d{2}[a-z]?-\d{2}", elem_id):
            self.exercise_ids.add(elem_id)
        if t == "figure" and re.fullmatch(r"fig-\d+[a-z]?", elem_id):
            self.figure_ids.add(elem_id)
        if re.fullmatch(r"eq-\d+[a-z]?-\d+", elem_id):
            self.equation_ids.add(elem_id)

        if t == "a" and "skip-link" in cls_tokens:
            self.skip_links.append(attr_map.get("href") or "")
        if t == "details" and "sidebar-drawer" in cls_tokens:
            self.sidebar_drawers += 1
        if t == "ul" and "toc-sub" in cls_tokens:
            self._in_toc_sub_depth += 1
        if t == "div" and "table-wrap" in cls_tokens:
            self.table_wraps += 1
        if t == "table":
            self.tables += 1
        if t == "thead":
            self._in_thead_depth += 1
        if t == "th":
            if (attr_map.get("scope") or "").lower() == "col":
                self.th_scope_col += 1
            elif self._in_thead_depth > 0:
                self.thead_th_without_scope += 1

        if t == "audio":
            self.audio_tags.append(attr_map)
        if t in {"audio", "video"} and "autoplay" in attr_map:
            self.autoplay_elements.append(t)

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if self._skip_stack:
            if self._skip_stack[-1] == t:
                self._skip_stack.pop()
            return
        if t == "ul" and self._in_toc_sub_depth > 0:
            self._in_toc_sub_depth -= 1
        if t == "thead" and self._in_thead_depth > 0:
            self._in_thead_depth -= 1

    def handle_data(self, data: str) -> None:
        if self._skip_stack:
            return
        if self._in_toc_sub_depth > 0 and data.strip():
            self.toc_sub_texts.append(data)


def verify_site_contract(
    site_dir: Path,
    manifest: dict,
    expected_digest: str,
    errors: list[str],
    *,
    expected_chapters: int = EXPECTED_CHAPTERS,
    expected_research: int = EXPECTED_RESEARCH,
    expected_figures: int = EXPECTED_FIGURES,
    expected_exercises: int = EXPECTED_EXERCISES,
    expected_audio_tags: int = EXPECTED_SITE_AUDIO_TAGS,
    expected_min_eq_anchors: int = EXPECTED_SITE_MIN_EQ_ANCHORS,
    check_audio_wav_inventory: bool = False,
) -> None:
    """Enforce hardcoded HTML, accessibility, audio, offline, and anchor contracts for a built site."""
    site_label = site_dir.relative_to(ROOT).as_posix()

    if check_audio_wav_inventory:
        wav_files = sorted((ROOT / "codes" / "chapters").glob("ch*/audio/*.wav"))
        if len(wav_files) != EXPECTED_AUDIO_WAVS:
            errors.append(
                f"Expected exactly {EXPECTED_AUDIO_WAVS} audio WAV files under codes/chapters/ch*/audio/, "
                f"found {len(wav_files)}"
            )
        empty_wavs = [p.relative_to(ROOT).as_posix() for p in wav_files if p.stat().st_size <= 44]
        if empty_wavs:
            errors.append(f"Empty/corrupt audio WAV files: {empty_wavs[:5]}")

    chapters = authored_chapters(manifest)
    handbooks = authored_research(manifest)
    if len(chapters) != expected_chapters:
        errors.append(f"{site_label}: manifest authored chapters={len(chapters)}, expected {expected_chapters}")
    if len(handbooks) != expected_research:
        errors.append(f"{site_label}: manifest authored research={len(handbooks)}, expected {expected_research}")

    if not (site_dir / "index.html").is_file():
        errors.append(f"Missing landing page: {site_label}/index.html")

    expected_pages: list[Path] = []
    expected_ch_names: set[str] = set()
    for ch in chapters:
        expected_ch_names.add(ch["html"])
        expected_pages.append(site_dir / ch["html"])
    expected_rs_names: set[str] = set()
    for hb in handbooks:
        expected_rs_names.add(hb["html"])
        expected_pages.append(site_dir / "research" / hb["html"])

    if site_dir.is_dir():
        actual_ch_names = {p.name for p in site_dir.glob("*.html")}
        if actual_ch_names != expected_ch_names:
            missing = sorted(expected_ch_names - actual_ch_names)
            extra = sorted(actual_ch_names - expected_ch_names)
            errors.append(
                f"{site_label}/ HTML chapter inventory differs from {expected_chapters} baseline "
                f"(actual={len(actual_ch_names)}, missing={missing[:5]}, extra={extra[:5]})"
            )
        rs_dir = site_dir / "research"
        actual_rs_names = {p.name for p in rs_dir.glob("*.html")} if rs_dir.is_dir() else set()
        if actual_rs_names != expected_rs_names:
            missing = sorted(expected_rs_names - actual_rs_names)
            extra = sorted(actual_rs_names - expected_rs_names)
            errors.append(
                f"{site_label}/research/ HTML inventory differs from {expected_research} baseline "
                f"(actual={len(actual_rs_names)}, missing={missing[:5]}, extra={extra[:5]})"
            )
    else:
        errors.append(f"Missing built site directory: {site_label}/")
        return

    total_audio_tags = 0
    total_table_wraps = 0
    total_th_scope_col = 0
    all_exercise_ids: set[str] = set()
    all_figure_ids: set[str] = set()
    all_equation_ids: set[str] = set()

    for html_path in expected_pages:
        rel = html_path.relative_to(ROOT).as_posix()
        if not html_path.is_file():
            errors.append(f"Missing site page: {rel}")
            continue
        html = html_path.read_text(encoding="utf-8")
        if f'content="{expected_digest}"' not in html:
            errors.append(f"Stale site page digest in {rel} (re-run site builder)")
        if "bilingual_complete" in html:
            errors.append(f"Stale phase token 'bilingual_complete' found in {rel}")
        for cdn in FORBIDDEN_CDN_SUBSTRINGS:
            if cdn in html:
                errors.append(f"Forbidden external CDN reference {cdn!r} in {rel}")

        for raw_toc in TOC_SUB_RAW_RE.findall(html):
            if DOUBLE_ESCAPED_ENTITY_RE.search(raw_toc):
                errors.append(f"Double-escaped HTML entity in .toc-sub of {rel}")

        inspector = SiteDomInspector()
        inspector.feed(html)
        inspector.close()

        if "#main-content" not in inspector.skip_links:
            errors.append(f"Missing .skip-link to #main-content in {rel}")
        if inspector.main_content_ids != 1:
            errors.append(
                f"Expected unique id='main-content' in {rel}, found {inspector.main_content_ids}"
            )
        if inspector.sidebar_drawers != 1:
            errors.append(
                f"Expected <details class='sidebar-drawer'> in {rel}, found {inspector.sidebar_drawers}"
            )
        if inspector.autoplay_elements:
            errors.append(f"Autoplay attribute found on {inspector.autoplay_elements} in {rel}")
        if inspector.external_asset_urls:
            errors.append(f"External asset URLs in {rel}: {inspector.external_asset_urls[:3]}")
        if inspector.thead_th_without_scope:
            errors.append(
                f"{inspector.thead_th_without_scope} <thead> <th> cell(s) missing scope='col' in {rel}"
            )
        for toc_text in inspector.toc_sub_texts:
            if LITERAL_ENTITY_RE.search(toc_text):
                errors.append(f"Literal HTML entity in .toc-sub of {rel}: {toc_text!r}")

        for audio_attrs in inspector.audio_tags:
            total_audio_tags += 1
            if "controls" not in audio_attrs:
                errors.append(f"<audio> missing controls attribute in {rel}")
            if audio_attrs.get("preload") != "none":
                errors.append(f"<audio> must set preload='none' in {rel}")
            src = (audio_attrs.get("src") or "").strip()
            if not src:
                errors.append(f"<audio> missing src attribute in {rel}")
            else:
                resolved_wav = (html_path.parent / urlsplit(src).path).resolve()
                if not resolved_wav.is_file():
                    errors.append(f"Broken <audio src={src!r}> target in {rel}")

        total_table_wraps += inspector.table_wraps
        total_th_scope_col += inspector.th_scope_col
        all_exercise_ids.update(inspector.exercise_ids)
        all_figure_ids.update(inspector.figure_ids)
        all_equation_ids.update(inspector.equation_ids)

    if total_audio_tags != expected_audio_tags:
        errors.append(
            f"{site_label}/ total <audio> tags={total_audio_tags}, expected {expected_audio_tags}"
        )
    if len(all_exercise_ids) != expected_exercises:
        errors.append(
            f"{site_label}/ unique id='eXX-YY' anchors={len(all_exercise_ids)}, expected {expected_exercises}"
        )
    expected_fig_ids = set(EXPECTED_FIGURE_IDS)
    if len(expected_fig_ids) != expected_figures or all_figure_ids != expected_fig_ids:
        missing = sorted(expected_fig_ids - all_figure_ids)
        extra = sorted(all_figure_ids - expected_fig_ids)
        errors.append(
            f"{site_label}/ <figure id='fig-N'> count={len(all_figure_ids)}, expected {expected_figures} "
            f"(missing={missing[:5]}, extra={extra[:5]})"
        )
    if len(all_equation_ids) < expected_min_eq_anchors:
        errors.append(
            f"{site_label}/ unique id='eq-*' anchors={len(all_equation_ids)}, expected >= {expected_min_eq_anchors}"
        )
    if total_table_wraps == 0:
        errors.append(f"{site_label}/ missing .table-wrap accessible table wrappers")
    if total_th_scope_col == 0:
        errors.append(f"{site_label}/ missing <th scope='col'> table header cells")


def verify_pdf_contract(
    pdf_path: Path,
    manifest: dict,
    errors: list[str],
    *,
    expected_lang: str,
    expected_font_size: float,
    expected_min_pages: int,
    expected_min_formulas: int,
    expected_min_lbody: int,
    html_builder: Callable[[str], tuple[str, list[dict]]],
    digest_fn: Callable[[], str],
    label: str,
) -> None:
    """Enforce PDF/UA structural tags, CTM scale, links, bookmarks, and input provenance."""
    if not pdf_path.is_file():
        errors.append(f"Missing compiled {label}: {pdf_path.relative_to(ROOT).as_posix()}")
        return
    size = pdf_path.stat().st_size
    max_bytes = int(manifest["pdf_max_bytes"])
    if size <= 0 or size >= max_bytes:
        errors.append(f"Invalid or oversized {label} ({size} bytes, limit {max_bytes}): {pdf_path.name}")

    try:
        reader = PdfReader(str(pdf_path))
    except Exception as exc:
        errors.append(f"Failed to open {label} with pypdf: {exc}")
        return

    if len(reader.pages) < expected_min_pages:
        errors.append(f"{label} page count too small: {len(reader.pages)} < {expected_min_pages}")
    if not reader.outline:
        errors.append(f"{label} missing outline bookmarks")
    if reader.pages:
        try:
            page1_text = reader.pages[0].extract_text() or ""
        except Exception as exc:
            errors.append(f"{label} failed to extract cover page 1 text: {exc}")
        else:
            if "bilingual_complete" in page1_text:
                errors.append(
                    f"{label} cover page 1 contains stale phase token 'bilingual_complete'"
                )

    root = reader.trailer["/Root"]
    if not build_pdf.pdf_marked_true(reader):
        errors.append(f"{label} missing /MarkInfo /Marked true")
    if "/StructTreeRoot" not in root:
        errors.append(f"{label} missing /StructTreeRoot (must export tagged PDF)")

    raw_lang = root.get("/Lang")
    if raw_lang is not None and hasattr(raw_lang, "get_object"):
        raw_lang = raw_lang.get_object()
    actual_lang = str(raw_lang or "")
    if actual_lang != expected_lang:
        errors.append(f"{label} /Lang mismatch: expected {expected_lang!r}, got {actual_lang!r}")

    vp = root.get("/ViewerPreferences")
    vp_obj = vp.get_object() if vp is not None and hasattr(vp, "get_object") else vp
    display_title = vp_obj.get("/DisplayDocTitle") if isinstance(vp_obj, dict) else None
    if hasattr(display_title, "get_object"):
        display_title = display_title.get_object()
    if not (isinstance(display_title, BooleanObject) and display_title.value is True):
        errors.append(f"{label} missing /ViewerPreferences /DisplayDocTitle true")

    meta_ref = root.get("/Metadata")
    meta_obj = meta_ref.get_object() if meta_ref is not None and hasattr(meta_ref, "get_object") else None
    if (
        meta_obj is None
        or meta_obj.get("/Type") != "/Metadata"
        or meta_obj.get("/Subtype") != "/XML"
    ):
        errors.append(f"{label} missing valid XMP /Metadata XML stream")
    else:
        meta_bytes = meta_obj.get_data()
        if not meta_bytes.strip():
            errors.append(f"{label} missing valid XMP /Metadata XML stream")
        else:
            meta_xml = meta_bytes.decode("utf-8", errors="replace")
            if "pdfuaid:part" not in meta_xml:
                errors.append(f"{label} XMP /Metadata missing PDF/UA identifier 'pdfuaid:part'")

    try:
        tag_stats = build_pdf.validate_pdf_structure_tags(reader)
        formula_count = int(tag_stats.get("formula_count", 0))
        actual_text_count = int(tag_stats.get("actual_text_count", 0))
        lbody_count = int(tag_stats.get("lbody_count", 0))
        if formula_count < expected_min_formulas:
            errors.append(f"{label} /Formula count {formula_count} < {expected_min_formulas}")
        if actual_text_count < expected_min_formulas:
            errors.append(f"{label} /ActualText count {actual_text_count} < {expected_min_formulas}")
        if lbody_count < expected_min_lbody:
            errors.append(f"{label} /LBody count {lbody_count} < {expected_min_lbody}")
        if not tag_stats.get("role_map_keys"):
            errors.append(f"{label} /StructTreeRoot /RoleMap is empty")
        if not tag_stats.get("has_xmp"):
            errors.append(f"{label} missing XMP /Metadata")
    except (SystemExit, Exception) as exc:
        errors.append(f"{label} structure tags validation failed: {exc}")

    try:
        min_ctm = build_pdf.validate_pdf_body_scale(
            reader, expected_font_size=expected_font_size, lang=expected_lang
        )
        if min_ctm < 0.74:
            errors.append(f"{label} body shrunk by Chrome (min_CTM={min_ctm:.4f} < 0.74)")
    except (SystemExit, Exception) as exc:
        errors.append(f"{label} body scale CTM check failed: {exc}")

    try:
        build_pdf.validate_pdf_links(pdf_path, reader=reader)
    except (SystemExit, Exception) as exc:
        errors.append(f"{label} link/bookmark validation failed: {exc}")

    try:
        verify_pdf_input_metadata(reader, html_builder, digest_fn)
    except (SystemExit, Exception) as exc:
        errors.append(f"{label} provenance metadata check failed: {exc}")


# ---------------------------------------------------------------------------
# ZH Publication Gate Checks
# ---------------------------------------------------------------------------


def check_chapters(manifest: dict, errors: list[str]) -> None:
    chapters = authored_chapters(manifest)
    research = authored_research(manifest)

    if len(chapters) != EXPECTED_CHAPTERS:
        errors.append(
            f"Expected exactly {EXPECTED_CHAPTERS} authored chapters in scripts/book_manifest.json, "
            f"got {len(chapters)}"
        )
    if len(research) != EXPECTED_RESEARCH:
        errors.append(
            f"Expected exactly {EXPECTED_RESEARCH} authored research handbooks in scripts/book_manifest.json, "
            f"got {len(research)}"
        )

    expected_ch_files = {ch["file"] for ch in chapters}
    actual_ch_files = {p.name for p in (ROOT / "chapters").glob("*.md")}
    if actual_ch_files != expected_ch_files or len(actual_ch_files) != EXPECTED_CHAPTERS:
        missing = sorted(expected_ch_files - actual_ch_files)
        extra = sorted(actual_ch_files - expected_ch_files)
        errors.append(
            f"chapters/*.md inventory differs from hardcoded {EXPECTED_CHAPTERS} baseline "
            f"(actual={len(actual_ch_files)}, missing={missing[:5]}, extra={extra[:5]})"
        )

    research_dir = ROOT / "codes" / "chapters" / "ch00" / "research"
    expected_rs_files = {hb["file"] for hb in research}
    actual_rs_files = {p.name for p in research_dir.glob("*.md")}
    if actual_rs_files != expected_rs_files or len(actual_rs_files) != EXPECTED_RESEARCH:
        missing = sorted(expected_rs_files - actual_rs_files)
        extra = sorted(actual_rs_files - expected_rs_files)
        errors.append(
            f"codes/chapters/ch00/research/*.md inventory differs from hardcoded {EXPECTED_RESEARCH} baseline "
            f"(actual={len(actual_rs_files)}, missing={missing[:5]}, extra={extra[:5]})"
        )

    deny_arxiv_re, retired_re = build_denylist_regexes(manifest)
    total_tags = 0
    seen_exercises: set[str] = set()
    total_exercises = 0

    for ch in chapters:
        path = ROOT / "chapters" / ch["file"]
        display = f"chapters/{ch['file']}"
        if not path.is_file():
            errors.append(f"Missing authored chapter: {display}")
            continue
        text = path.read_text(encoding="utf-8")

        # Monotonic numeric \tag{c-k} (including NNx suffix chapters like 10a-1) + exact whole-book \tag count
        numeric_tags = [(m.group(1), int(m.group(2))) for m in TAG_RE.finditer(text)]
        if numeric_tags:
            ks = [k for _, k in numeric_tags]
            if ks != list(range(1, len(ks) + 1)):
                errors.append(f"Non-monotonic \\tag numbering in {display}: {ks}")
        total_tags += len(ALL_TAG_RE.findall(text))

        # Unique <a id="eXX-YY"></a> exercise anchors
        for ex_id in EXERCISE_ANCHOR_RE.findall(text):
            total_exercises += 1
            if ex_id in seen_exercises:
                errors.append(f"Duplicate exercise anchor {ex_id!r} in {display}")
            seen_exercises.add(ex_id)

        check_markdown_hygiene(path, text, display, deny_arxiv_re, retired_re, errors)

    if total_tags != EXPECTED_EQUATIONS:
        errors.append(
            f"Expected exactly {EXPECTED_EQUATIONS} total \\tag equations across chapters/, got {total_tags}"
        )
    if total_exercises != EXPECTED_EXERCISES or len(seen_exercises) != EXPECTED_EXERCISES:
        errors.append(
            f"Expected exactly {EXPECTED_EXERCISES} unique exercise anchors across chapters/, "
            f"got total={total_exercises}, unique={len(seen_exercises)}"
        )

    for hb in research:
        path = research_dir / hb["file"]
        display = f"codes/chapters/ch00/research/{hb['file']}"
        if not path.is_file():
            errors.append(f"Missing research handbook: {display}")
            continue
        text = path.read_text(encoding="utf-8")
        check_markdown_hygiene(path, text, display, deny_arxiv_re, retired_re, errors)


def check_figures(manifest: dict, errors: list[str]) -> None:
    figs = authored_figures(manifest)
    if len(figs) != EXPECTED_FIGURES:
        errors.append(
            f"Expected exactly {EXPECTED_FIGURES} authored figures in scripts/book_manifest.json, got {len(figs)}"
        )
    portable_figure_report_checks.check_portable_figure_reports(errors, root=ROOT, check_en=False)


def check_labs(manifest: dict, errors: list[str]) -> None:
    labs = authored_labs(manifest)
    if len(labs) != EXPECTED_LABS:
        errors.append(
            f"Expected exactly {EXPECTED_LABS} authored browser labs in scripts/book_manifest.json, got {len(labs)}"
        )
    expected_lab_names = {Path(lab["file"]).name for lab in labs}
    actual_lab_names = {p.name for p in (ROOT / "assets" / "readme" / "lab").glob("lab*.html")}
    if actual_lab_names != expected_lab_names or len(actual_lab_names) != EXPECTED_LABS:
        missing = sorted(expected_lab_names - actual_lab_names)
        extra = sorted(actual_lab_names - expected_lab_names)
        errors.append(
            f"assets/readme/lab/lab*.html inventory differs from hardcoded {EXPECTED_LABS} baseline "
            f"(actual={len(actual_lab_names)}, missing={missing[:5]}, extra={extra[:5]})"
        )

    for lab in labs:
        path = ROOT / lab["file"]
        if not path.is_file():
            errors.append(f"Missing authored browser lab: {lab['file']}")
            continue
        text = path.read_text(encoding="utf-8")
        if AUTOPLAY_ATTR_RE.search(text):
            errors.append(f"Browser lab must not enable audio/video autoplay attribute: {lab['file']}")
        for cdn in FORBIDDEN_CDN_SUBSTRINGS:
            if cdn in text:
                errors.append(f"Browser lab contains forbidden external CDN reference {cdn!r}: {lab['file']}")
        inspector = SiteDomInspector()
        inspector.feed(text)
        inspector.close()
        if inspector.external_asset_urls:
            errors.append(
                f"Browser lab loads external asset URLs {inspector.external_asset_urls[:3]}: {lab['file']}"
            )


def check_lockfile(manifest: dict, errors: list[str]) -> None:
    lock_path = ROOT / "codes" / "chapters" / "ch00" / "SOURCES.lock.json"
    fetcher_path = ROOT / "codes" / "chapters" / "ch00" / "upstream" / "fetch_upstreams.py"
    if not fetcher_path.is_file():
        errors.append("Missing codes/chapters/ch00/upstream/fetch_upstreams.py")
    if not lock_path.is_file():
        errors.append("Missing codes/chapters/ch00/SOURCES.lock.json")
        return

    data = strict_json_loads(lock_path.read_bytes())
    repos = data.get("repositories", [])
    if not isinstance(repos, list):
        errors.append("SOURCES.lock.json 'repositories' must be a JSON list")
        return

    if len(repos) != EXPECTED_LOCKFILE_TOTAL:
        errors.append(
            f"SOURCES.lock.json expected exactly {EXPECTED_LOCKFILE_TOTAL} repositories, got {len(repos)}"
        )
    declared_total = data.get("total_repositories")
    if declared_total is not None and declared_total != EXPECTED_LOCKFILE_TOTAL:
        errors.append(
            f"SOURCES.lock.json total_repositories={declared_total} != {EXPECTED_LOCKFILE_TOTAL}"
        )

    seen_ids: set[str] = set()
    seen_urls: set[str] = set()
    pinned_valid = 0

    for idx, entry in enumerate(repos):
        if not isinstance(entry, dict):
            errors.append(f"SOURCES.lock.json repositories[{idx}] must be a JSON object")
            continue
        rid = str(entry.get("id") or f"index-{idx}")
        if rid in seen_ids:
            errors.append(f"SOURCES.lock.json duplicate repository id: {rid}")
        seen_ids.add(rid)

        for req in LOCKFILE_REQUIRED_TEXT_FIELDS:
            val = entry.get(req)
            if not isinstance(val, str) or not val.strip():
                errors.append(f"SOURCES.lock.json entry {rid} missing required field {req!r}")

        if not isinstance(entry.get("fetch_enabled"), bool):
            errors.append(f"SOURCES.lock.json entry {rid} must have boolean 'fetch_enabled'")
        if not isinstance(entry.get("entrypoints"), list):
            errors.append(f"SOURCES.lock.json entry {rid} must have list 'entrypoints'")

        url = entry.get("url")
        if isinstance(url, str):
            if url in seen_urls:
                errors.append(f"SOURCES.lock.json duplicate repository URL: {url}")
            seen_urls.add(url)

        if entry.get("fetch_status") == "pinned":
            sha = entry.get("commit_sha")
            if isinstance(sha, str) and FULL_GIT_SHA_RE.fullmatch(sha):
                pinned_valid += 1
            else:
                errors.append(
                    f"SOURCES.lock.json pinned entry {rid} has invalid 40-lowercase-hex commit_sha: {sha!r}"
                )

    if pinned_valid < EXPECTED_LOCKFILE_MIN_PINNED:
        errors.append(
            f"SOURCES.lock.json expected >= {EXPECTED_LOCKFILE_MIN_PINNED} pinned entries with valid "
            f"40-char SHA, got {pinned_valid}"
        )


def check_site(manifest: dict, errors: list[str]) -> None:
    expected_digest = build_site.site_source_digest(manifest)
    verify_site_contract(
        ROOT / "site",
        manifest,
        expected_digest,
        errors,
        expected_chapters=EXPECTED_CHAPTERS,
        expected_research=EXPECTED_RESEARCH,
        expected_figures=EXPECTED_FIGURES,
        expected_exercises=EXPECTED_EXERCISES,
        expected_audio_tags=EXPECTED_SITE_AUDIO_TAGS,
        expected_min_eq_anchors=EXPECTED_SITE_MIN_EQ_ANCHORS,
        check_audio_wav_inventory=True,
    )


def check_pdf(manifest: dict, errors: list[str]) -> None:
    pdf_path = ROOT / "dist" / manifest["pdf_filename_zh"]
    verify_pdf_contract(
        pdf_path,
        manifest,
        errors,
        expected_lang="zh-CN",
        expected_font_size=16.0,
        expected_min_pages=EXPECTED_PDF_MIN_PAGES,
        expected_min_formulas=EXPECTED_PDF_MIN_FORMULAS,
        expected_min_lbody=EXPECTED_PDF_MIN_LBODY,
        html_builder=lambda d: build_pdf.build_combined_html(d, manifest),
        digest_fn=lambda: build_pdf.pdf_source_digest(manifest),
        label="ZH PDF",
    )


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
        f"QUALITY CHECK PASSED: {EXPECTED_CHAPTERS} authored chapters, "
        f"{EXPECTED_RESEARCH} research handbooks, {EXPECTED_FIGURES} ZH figures & 91 reports, "
        f"{EXPECTED_LABS} labs, {EXPECTED_AUDIO_WAVS} WAVs ({EXPECTED_SITE_AUDIO_TAGS} site players), "
        f"{EXPECTED_EXERCISES} exercises, {EXPECTED_EQUATIONS} equation tags, "
        f"{EXPECTED_LOCKFILE_TOTAL} lockfile repos, site/ & dist/{manifest['pdf_filename_zh']} verified."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
