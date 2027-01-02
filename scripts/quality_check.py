#!/usr/bin/env python3
"""Publication quality gate for omni-language-model-tutorial (Chinese edition).

Manifest-driven (`scripts/book_manifest.json` Single Source of Truth + `quality_floors`)
and anti-regression verifier covering:
- Authored chapters & research handbooks (bidirectional manifest==disk parity,
  monotonic \\tag{c-k} equations, grouped/monotonic eXX-YY exercise anchors,
  figure registration parity, ../figures/svg/*.svg allowlist, blockquote/table
  math hygiene, relative links, denylisted arXiv IDs, and retired acronyms)
- Registered ZH PNG figures & strict JSON numerical reports via
  ``scripts.portable_figure_report_checks``
- Offline interactive browser labs (manifest==disk parity, zero autoplay, zero CDN URLs)
- ``SOURCES.lock.json`` (100% pinned 40-hex SHAs, >= quality_floors.min_lockfile_pinned)
- Deterministic audio WAVs & static ``site/`` HTML accessibility/offline/anchor contracts
- Tagged PDF/UA 9-volume hardcover series (v3.0 ``Vol.0–Vol.8``:
  ``dist/omni-lm-tutorial-vol{0..8}.pdf`` via ``book_manifest.json`` &
  ``dist/PDF_MANIFEST.json``, preserving legacy compatibility alias checks
  when configured): structure, CTM scale, links, bookmarks, cover-page hygiene,
  XMP ``pdfuaid:part``, and canonical HTML input provenance.
"""
from __future__ import annotations

import argparse
import hashlib
from html.parser import HTMLParser
import json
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
from scripts import build_pdf, build_site, manifest_utils as _manifest_utils, portable_figure_report_checks
from scripts.build_markdown_helpers import (
    _inside_sorted_ranges,
    _math_ranges,
    _merge_ranges,
    code_block_ranges,
)
from scripts.manifest_utils import (
    active_architecture,
    active_volume_keys,
    authored_chapters,
    authored_exercise_docs,
    authored_figures,
    authored_labs,
    authored_micro_simulators,
    authored_research,
    exercise_doc_path,
    is_v3_active,
    load_manifest,
    manifest_figure_html_ids,
    pdf_delivery_mode,
    quality_floors,
    retired_lab_redirects,
    v3_architecture,
    valid_figure_host_dirs,
    volume_pdf_gates,
)
from scripts.pdf_input_identity import verify_pdf_input_metadata

EXPECTED_SITE_MIN_EQ_ANCHORS = quality_floors().get("min_equations") or 150
EXPECTED_PDF_MIN_PAGES = quality_floors().get("pdf_min_pages") or 320
EXPECTED_PDF_MIN_FORMULAS = quality_floors().get("pdf_min_formulas") or 2500
EXPECTED_PDF_MIN_LBODY = 500
PDF_VOLUME_EXTRA_FLOORS: dict[str, dict[str, int]] = {
    "vol2_frontiers_handbooks": {"min_pages": 150, "min_formulas": 500, "min_lbody": 200},
    "vol3_workbook_reference": {"min_pages": 180, "min_formulas": 2000, "min_lbody": 250},
}
VALID_PDF_CHECK_MODES: tuple[str, ...] = ("auto", "local", "release-manifest")
SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


_V4_EQ_PREFIX_PAT_FALLBACK = (
    r"(?:0[a-c]?|[1-9]|[1-5]\d|6[0-3]|[ABC]|CAP|S(?:0|[1-9]|[1-5]\d|6[0-3])|H[0-7])"
)
_V3_EQ_PREFIX_PAT_FALLBACK = (
    r"(?:0[a-c]?|[1-9]|[12]\d|3[0-7]|[ABC]|S(?:[1-9]|[12]\d|3[0-8])|H[0-7])"
)


def _v4_architecture(manifest: dict | None = None) -> dict:
    fn = getattr(_manifest_utils, "v4_architecture", None)
    if callable(fn):
        arch = fn(manifest)
        return arch if isinstance(arch, dict) else {}
    data = load_manifest() if manifest is None else manifest
    arch = data.get("v4_architecture")
    return arch if isinstance(arch, dict) else {}


def _is_v4_active(manifest: dict | None = None) -> bool:
    fn = getattr(_manifest_utils, "is_v4_active", None)
    if callable(fn):
        return bool(fn(manifest))
    return _v4_architecture(manifest).get("active") is True


def _is_v3_or_v4_active(manifest: dict | None = None) -> bool:
    return _is_v4_active(manifest) or is_v3_active(manifest)


def _active_eq_prefix_pat(manifest: dict | None = None) -> str:
    attr = getattr(_manifest_utils, "active_eq_prefix_pat", None)
    if callable(attr):
        raw = attr(manifest)
        pat = raw.pattern if isinstance(raw, re.Pattern) else str(raw)
    elif isinstance(attr, re.Pattern):
        pat = attr.pattern
    elif isinstance(attr, str) and attr:
        pat = attr
    elif _is_v4_active(manifest):
        pat = _V4_EQ_PREFIX_PAT_FALLBACK
    else:
        pat = getattr(_manifest_utils, "V3_EQ_PREFIX_PAT", _V3_EQ_PREFIX_PAT_FALLBACK)
    if pat.startswith("^"):
        pat = pat[1:]
    if pat.endswith("$"):
        pat = pat[:-1]
    return pat


def equation_tag_regex(manifest: dict | None = None) -> re.Pattern[str]:
    """Return compiled \\tag{<prefix>-<num>[sub]} regex derived from active_eq_prefix_pat."""
    pat = _active_eq_prefix_pat(manifest)
    return re.compile(rf"\\tag\{{({pat})-(\d+)([a-z]?)\}}")


def effective_quality_floors(manifest: dict | None = None) -> dict[str, int]:
    """Return active quality floors (merging v3/v4 architecture floors when active)."""
    data = load_manifest() if manifest is None else manifest
    merged = dict(quality_floors(data))
    if is_v3_active(data):
        v3_floors = v3_architecture(data).get("quality_floors_v3")
        if isinstance(v3_floors, dict):
            for k, v in v3_floors.items():
                if isinstance(v, int) and not isinstance(v, bool):
                    merged[k] = v
    if _is_v4_active(data):
        v4_arch = _v4_architecture(data)
        for floor_key in ("quality_floors_v4", "quality_floors"):
            v4_floors = v4_arch.get(floor_key)
            if isinstance(v4_floors, dict):
                for k, v in v4_floors.items():
                    if isinstance(v, int) and not isinstance(v, bool):
                        merged[k] = v
    return merged


def resolve_pdf_mode(manifest: dict, pdf_mode: str = "auto") -> str:
    """Resolve effective PDF check mode ('local' or 'release-manifest')."""
    mode = (pdf_mode or "auto").strip()
    if mode == "auto":
        return pdf_delivery_mode(manifest)
    if mode not in {"local", "release-manifest"}:
        raise ValueError(
            f"Invalid --pdf-mode {pdf_mode!r} (expected one of {VALID_PDF_CHECK_MODES})"
        )
    return mode


def _extract_arch_volumes_map(arch: dict | None) -> dict[str, dict]:
    if not isinstance(arch, dict):
        return {}
    raw_pdf = arch.get("pdf_volumes")
    if isinstance(raw_pdf, dict) and raw_pdf:
        return raw_pdf
    raw_vols = arch.get("volumes")
    if isinstance(raw_vols, list) and raw_vols:
        out: dict[str, dict] = {}
        for idx, item in enumerate(raw_vols):
            if isinstance(item, dict):
                key = str(item.get("key") or f"vol{idx:02d}")
                out[key] = item
        return out
    if isinstance(raw_vols, dict) and raw_vols:
        return raw_vols
    return {}


def active_pdf_volume_keys(manifest: dict) -> list[str]:
    """Return active PDF volume keys from manifest (12-vol v4.0, 9-vol v3.0, or legacy fallback)."""
    if _is_v4_active(manifest):
        v4_vols = _extract_arch_volumes_map(_v4_architecture(manifest))
        if v4_vols:
            return list(v4_vols.keys())
    keys = active_volume_keys(manifest)
    return keys if keys else list(build_pdf.THREE_VOLUME_KEYS)


def _manifest_volume_spec(manifest: dict, volume: str) -> dict | None:
    if _is_v4_active(manifest):
        arch_order = ("v4_architecture", "v3_architecture", "v2_architecture")
    elif is_v3_active(manifest):
        arch_order = ("v3_architecture", "v4_architecture", "v2_architecture")
    else:
        arch_order = ("v2_architecture", "v3_architecture", "v4_architecture")
    for arch_key in arch_order:
        vols = _extract_arch_volumes_map(manifest.get(arch_key))
        if volume in vols and isinstance(vols[volume], dict):
            return vols[volume]
    return None


def pdf_volume_gates(manifest: dict, volume: str) -> dict[str, int | float]:
    """Return effective per-volume PDF quality gates via ``manifest_utils.volume_pdf_gates``.

    Uses explicit ``pdf_gates`` or ``quality_floors`` declared in ``book_manifest.json``
    (e.g. all v3/v4 volumes) when present; for legacy v2 volumes without an explicit
    ``pdf_gates`` block, preserves legacy per-volume page/formula/LBody floors while
    inheriting ``max_bytes`` and ``min_ctm`` from ``manifest_utils.volume_pdf_gates``.
    """
    vol_spec = _manifest_volume_spec(manifest, volume)
    explicit_gates = None
    if isinstance(vol_spec, dict):
        for gkey in ("pdf_gates", "quality_floors"):
            cand = vol_spec.get(gkey)
            if isinstance(cand, dict) and cand:
                explicit_gates = cand
                break
    has_explicit_gates = explicit_gates is not None
    if has_explicit_gates and explicit_gates is not None:
        gates: dict[str, int | float] = dict(explicit_gates)
    else:
        try:
            gates = dict(volume_pdf_gates(manifest, volume))
        except KeyError:
            floors = effective_quality_floors(manifest)
            gates = {
                "min_pages": int(floors.get("pdf_min_pages") or EXPECTED_PDF_MIN_PAGES),
                "min_formulas": int(floors.get("pdf_min_formulas") or EXPECTED_PDF_MIN_FORMULAS),
                "max_bytes": int(manifest.get("pdf_max_bytes") or 52428800),
                "min_ctm": 0.74,
            }
    if not has_explicit_gates and volume in PDF_VOLUME_EXTRA_FLOORS:
        cfg = PDF_VOLUME_EXTRA_FLOORS[volume]
        gates["min_pages"] = cfg["min_pages"]
        gates["min_formulas"] = cfg["min_formulas"]
        gates["min_lbody"] = cfg["min_lbody"]
    else:
        gates.setdefault("min_lbody", EXPECTED_PDF_MIN_LBODY)
    gates.setdefault("max_bytes", int(manifest.get("pdf_max_bytes") or 52428800))
    gates.setdefault("min_ctm", 0.74)
    return gates


def pdf_volume_thresholds(manifest: dict, volume: str) -> tuple[int, int, int]:
    """Return (min_pages, min_formulas, min_lbody) for a concrete PDF hardcover volume."""
    gates = pdf_volume_gates(manifest, volume)
    return (
        int(gates["min_pages"]),
        int(gates["min_formulas"]),
        int(gates.get("min_lbody", EXPECTED_PDF_MIN_LBODY)),
    )


def volume_pdf_filename_for_check(manifest: dict, volume: str, *, english: bool = False) -> str:
    """Resolve the expected ``dist/<filename>`` for any active v2/v3 volume key."""
    vol_spec = _manifest_volume_spec(manifest, volume)
    if isinstance(vol_spec, dict):
        explicit_file = vol_spec.get("file_en" if english else "file")
        if isinstance(explicit_file, str) and explicit_file.strip():
            return Path(explicit_file.strip()).name
        slug = vol_spec.get("slug")
        if isinstance(slug, str) and slug.strip():
            stem = "omni-lm-tutorial-en" if english else "omni-lm-tutorial"
            return f"{stem}-{slug.strip()}.pdf"
    return build_pdf.volume_pdf_filename(manifest, volume, english=english)


def volume_slug_for_label(manifest: dict, volume: str) -> str:
    """Return a concise volume slug for diagnostic labels across v2 and v3 volumes."""
    vol_spec = _manifest_volume_spec(manifest, volume)
    if isinstance(vol_spec, dict) and isinstance(vol_spec.get("slug"), str) and vol_spec["slug"].strip():
        return vol_spec["slug"].strip()
    if volume in build_pdf.VOLUME_THEME_SPECS:
        return build_pdf.VOLUME_THEME_SPECS[volume]["slug"]
    return volume


def verify_pdf_alias_sha256(
    alias_path: Path,
    vol1_path: Path,
    errors: list[str],
    *,
    label: str,
) -> None:
    """Verify the legacy single-filename PDF alias is byte-for-byte identical to Volume I."""
    alias_disp = alias_path.relative_to(ROOT).as_posix() if alias_path.is_relative_to(ROOT) else str(alias_path)
    vol1_disp = vol1_path.relative_to(ROOT).as_posix() if vol1_path.is_relative_to(ROOT) else str(vol1_path)
    if not alias_path.is_file():
        errors.append(f"Missing compatibility {label} alias: {alias_disp}")
        return
    if not vol1_path.is_file():
        errors.append(f"Cannot verify compatibility {label} alias SHA-256: missing {vol1_disp}")
        return
    alias_sha = hashlib.sha256(alias_path.read_bytes()).hexdigest()
    vol1_sha = hashlib.sha256(vol1_path.read_bytes()).hexdigest()
    if alias_sha != vol1_sha:
        errors.append(
            f"Compatibility {label} alias SHA-256 mismatch: {alias_disp} ({alias_sha[:12]}) "
            f"!= {vol1_disp} ({vol1_sha[:12]})"
        )

MD_ZH_FIG_RE = re.compile(r"\.\./figures/(?!papers/)([A-Za-z0-9_.-]+\.png)")
MD_EN_FIG_RE = re.compile(r"\.\./figures_en/([A-Za-z0-9_.-]+\.png)")
UNCONVERTED_ZH_FIG_PATH_RE = re.compile(r"\.\./figures/(?!papers/)")
UNCONVERTED_HB_ZH_FIG_PATH_RE = re.compile(r"\.\./\.\./\.\./\.\./figures/(?!papers/)")
MD_PAPER_FIG_RE = re.compile(
    r"(?:\.\./)+figures/papers/((?:[A-Za-z0-9_-]+/)*(?:PF|pf)-[A-Za-z0-9_.-]+\.(?:png|jpg|jpeg|webp|svg))",
    re.I,
)
MD_PAPER_FIG_ANY_RE = re.compile(
    r"(?:\.\./)+figures/papers/((?:[A-Za-z0-9_-]+/)*[A-Za-z0-9_.-]+\.(?:png|jpg|jpeg|webp|svg))",
    re.I,
)
PAPER_FIG_SVG_PATH_RE = re.compile(
    r"^(?:\.\./)+figures/papers/((?:[A-Za-z0-9_-]+/)*[A-Za-z0-9_.-]+\.svg)$",
    re.I,
)
MD_ZH_SVG_RE = re.compile(r"\.\./figures/svg/([A-Za-z0-9_.-]+\.svg)")
MD_EN_SVG_RE = re.compile(r"\.\./figures_en/svg/([A-Za-z0-9_.-]+\.svg)")
MD_ANY_FIG_SVG_RE = re.compile(r"\.\./figures(?:_en)?/[^\s)\"']*\.svg")
HB_ZH_SVG_RE = re.compile(r"\.\./\.\./\.\./\.\./figures/svg/([A-Za-z0-9_.-]+\.svg)")
HB_EN_SVG_RE = re.compile(r"\.\./\.\./\.\./\.\./figures_en/svg/([A-Za-z0-9_.-]+\.svg)")
HB_ANY_FIG_SVG_RE = re.compile(r"(?:\.\./)+figures(?:_en)?/[^\s)\"']*\.svg")
MD_WAV_LINK_RE = re.compile(r"\]\(\s*([^)\s]+\.wav)\s*\)")
MD_AUDIO_LINK_RE = re.compile(r"\]\(\s*([^)\s]+\.(?:wav|ogg))\s*\)", re.I)
EXERCISE_ID_SPLIT_RE = re.compile(r"^e(\d{2}[a-z]?)-(\d{2})$")
EXERCISE_PROMPT_ANCHOR_RE = re.compile(r'<a\s+id="(q-e\d{2}[a-z]?-\d{2})"[^>]*></a>')
EXERCISE_FILE_RE = re.compile(r"^ex\d{2}[a-z]?_[^/]+\.md$")
EX_ANCHOR_TAG_RE = re.compile(r'<a\s+(?:id|name)="((?:e\d{2}[a-z]?-\d{2}|cap-\d{2}[a-z]?|sec-[A-Za-z0-9_-]+|ws-[A-Za-z0-9_-]+))"')
HB_ANCHOR_TAG_RE = re.compile(r'<a\s+(?:id|name)="((?:sec|ws)-[A-Za-z0-9_-]+)"')
HB_HEADING_NUM_RE = re.compile(r"^#{1,6}\s+(\d+[a-z]?(?:\.\d+)*)\b", re.M)
HB_NUMBERED_FILE_RE = re.compile(r"^0[1-7]_[^/]+\.md$")
ECOSYSTEM_VALID_TABS: frozenset[str] = frozenset({
    "tab-wizard",
    "tab-pricing",
    "tab-sota",
    "tab-license",
    "tab-metrics",
    "tab-ops",
    "tab-repos",
    "tab-datasets",
})


def valid_ecosystem_tabs(manifest: dict | None = None) -> frozenset[str]:
    """Return allowed ``ecosystem.html#tab-*`` fragment targets."""
    tabs = set(ECOSYSTEM_VALID_TABS)
    if isinstance(manifest, dict):
        for container in (manifest, active_architecture(manifest)):
            extra = container.get("ecosystem_valid_tabs") if isinstance(container, dict) else None
            if isinstance(extra, list):
                for item in extra:
                    if isinstance(item, str) and item.startswith("tab-"):
                        tabs.add(item)
    return frozenset(tabs)


def load_paper_figures_registry(root: Path = ROOT) -> dict[str, dict]:
    """Load registered primary-paper figure entries from ``figures/papers/MANIFEST.json``."""
    manifest_path = Path(root) / "figures" / "papers" / "MANIFEST.json"
    if not manifest_path.is_file():
        return {}
    try:
        data = strict_json_loads(manifest_path.read_bytes())
    except Exception:
        return {}
    figures = data.get("figures", []) if isinstance(data, dict) else []
    registry: dict[str, dict] = {}
    if isinstance(figures, list):
        for entry in figures:
            if not isinstance(entry, dict):
                continue
            raw_ref = str(entry.get("file") or entry.get("path") or "").strip().replace("\\", "/")
            if not raw_ref:
                continue
            rel_key = raw_ref[len("figures/papers/"):] if raw_ref.startswith("figures/papers/") else raw_ref.lstrip("/")
            if rel_key:
                registry[rel_key] = entry
            fname = Path(rel_key).name
            if fname and fname not in registry:
                registry[fname] = entry
    return registry


def extract_paper_figure_refs(text: str) -> list[str]:
    """Extract ordered ``PF-*`` paper-figure paths referenced outside fenced code blocks."""
    masked = mask_fenced_code(text)
    return MD_PAPER_FIG_RE.findall(masked)


def _paper_figure_disk_path(rel_ref: str, entry: dict, root: Path) -> Path:
    raw = str(entry.get("file") or entry.get("path") or rel_ref).strip().replace("\\", "/")
    if raw.startswith("figures/papers/"):
        return Path(root) / raw
    return Path(root) / "figures" / "papers" / raw.lstrip("/")


def validate_paper_figure_refs(
    masked_text: str,
    display: str,
    paper_registry: dict[str, dict],
    errors: list[str],
    *,
    root: Path = ROOT,
) -> list[str]:
    """Verify every ``../figures/papers/...`` reference is registered and present on disk."""
    all_refs = MD_PAPER_FIG_ANY_RE.findall(masked_text)
    for rel_ref in all_refs:
        entry = paper_registry.get(rel_ref) or paper_registry.get(Path(rel_ref).name)
        if entry is None:
            errors.append(
                f"Unregistered paper figure reference in {display}: figures/papers/{rel_ref}"
            )
            continue
        fpath = _paper_figure_disk_path(rel_ref, entry, root)
        if not fpath.is_file():
            errors.append(
                f"Missing paper figure file on disk for {display}: figures/papers/{rel_ref}"
            )
    return MD_PAPER_FIG_RE.findall(masked_text)


def is_registered_paper_svg(
    svg_ref: str,
    paper_registry: dict[str, dict],
    *,
    root: Path = ROOT,
) -> tuple[bool, str | None]:
    """Check whether ``svg_ref`` points to a registered ``figures/papers/*.svg`` asset."""
    m = PAPER_FIG_SVG_PATH_RE.fullmatch(svg_ref)
    if not m:
        return False, None
    rel_ref = m.group(1)
    entry = paper_registry.get(rel_ref) or paper_registry.get(Path(rel_ref).name)
    if entry is None:
        return False, f"unregistered paper SVG figures/papers/{rel_ref}"
    fmt = str(entry.get("format") or "svg").strip().lower()
    if fmt != "svg":
        return False, f"paper figure figures/papers/{rel_ref} has non-svg format={fmt!r}"
    if not _paper_figure_disk_path(rel_ref, entry, root).is_file():
        return False, f"missing paper SVG file figures/papers/{rel_ref}"
    return True, None

# Legacy synthetic WAVs superseded by Audio Pack v2 (retained on disk for backward compatibility).
LEGACY_V2_SUPERSEDED_SYNTH_WAVS: frozenset[str] = frozenset({
    "codes/chapters/ch06/audio/ch06_prosody_happy_high_f0.wav",
    "codes/chapters/ch06/audio/ch06_prosody_neutral.wav",
    "codes/chapters/ch06/audio/ch06_prosody_sad_slow.wav",
    "codes/chapters/ch18/audio/ch18_avatar_desync_lag120ms.wav",
    "codes/chapters/ch18/audio/ch18_avatar_lipsync_anchor.wav",
    "codes/chapters/ch18/audio/ch18_robot_contact_slip_impact.wav",
    "codes/chapters/ch18/audio/ch18_voiceguard_estop_workshop.wav",
})


def normalize_bilingual_wav_rel(rel: str) -> str:
    """Normalize Audio Pack v2 parallel ZH/EN clip filenames for 1:1 bilingual parity."""
    if not rel.startswith("assets/audio/v2/"):
        return rel
    norm = re.sub(r"/(hero|sarcasm)_(?:zh|en)_", r"/\1_LANG_", rel)
    norm = re.sub(r"/(broadcast_sibilant|estop_urgent)_(?:zh|en)\.wav$", r"/\1_LANG.wav", norm)
    return norm


def extract_markdown_wav_links(md_path: Path, md_text: str, root: Path = ROOT) -> list[str]:
    """Extract local Markdown audio links (``.wav`` and ``.ogg``) outside fenced code blocks."""
    c_ranges = code_block_ranges(md_text)
    c_starts = [a for a, _ in c_ranges]
    c_ends = [b for _, b in c_ranges]
    root_res = root.resolve()
    rels: list[str] = []
    for m in MD_AUDIO_LINK_RE.finditer(md_text):
        if _inside_sorted_ranges(c_starts, c_ends, m.start()):
            continue
        href = m.group(1).strip()
        parsed = urlsplit(href)
        if parsed.scheme or parsed.netloc:
            continue
        resolved = (md_path.parent / parsed.path).resolve()
        rels.append(resolved.relative_to(root_res).as_posix() if resolved.is_relative_to(root_res) else href)
    return rels


def extract_markdown_audio_links(md_path: Path, md_text: str, root: Path = ROOT) -> list[str]:
    """Alias for ``extract_markdown_wav_links`` covering both ``.wav`` and ``.ogg`` assets."""
    return extract_markdown_wav_links(md_path, md_text, root=root)


def validate_chapter_exercise_anchors(
    anchors: list[str],
    display: str,
    errors: list[str],
) -> None:
    """Verify per-chapter exercise anchors cover {1..N} exactly in at most 2 strictly increasing segments.

    Supports both single-sequence 1..N ordering and the grouped teaching layout
    (visible core exercises strictly increasing, followed by collapsed extended
    exercises strictly increasing).
    """
    if not anchors:
        return
    prefixes: set[str] = set()
    numbers: list[int] = []
    for ex_id in anchors:
        m = EXERCISE_ID_SPLIT_RE.fullmatch(ex_id)
        if not m:
            errors.append(f"Malformed exercise anchor {ex_id!r} in {display}")
            continue
        prefixes.add(m.group(1))
        numbers.append(int(m.group(2)))
    if len(prefixes) > 1:
        errors.append(f"Mixed chapter prefixes in exercise anchors of {display}: {sorted(prefixes)}")
    if numbers:
        expected = list(range(1, len(numbers) + 1))
        if sorted(numbers) != expected:
            errors.append(
                f"Non-monotonic exercise anchor numbering (must match 1..{len(numbers)} with no gaps/duplicates) "
                f"in {display}: {numbers}"
            )
            return
        runs = 1 + sum(1 for a, b in zip(numbers, numbers[1:]) if b <= a)
        if runs > 2:
            errors.append(
                f"Non-monotonic exercise anchor numbering (exceeds 2 strictly increasing segments: {runs} runs) "
                f"in {display}: {numbers}"
            )

def validate_monotonic_equation_tags(
    tags: list[tuple[str, int, str]],
    display: str,
    errors: list[str],
) -> None:
    """Verify per-chapter equation tags use a uniform prefix and monotonic sequence (allowing a,b,... sub-tags)."""
    if not tags:
        return
    tag_prefixes = {c for c, _, _ in tags}
    if len(tag_prefixes) > 1:
        errors.append(f"Mixed chapter prefixes in \\tag of {display}: {sorted(tag_prefixes)}")
        return
    prev_k, prev_sub = 0, ""
    for c, k, sub in tags:
        if sub == "":
            if k != prev_k + 1:
                errors.append(
                    f"Non-monotonic \\tag numbering in {display}: "
                    f"expected {c}-{prev_k + 1}, got {c}-{k}"
                )
            prev_k, prev_sub = k, ""
        else:
            valid_sub = (
                prev_k >= 1
                and k == prev_k
                and (
                    (prev_sub == "" and sub == "a")
                    or (prev_sub != "" and ord(sub) == ord(prev_sub) + 1)
                )
            )
            if not valid_sub:
                prev_label = f"{c}-{prev_k}{prev_sub}" if prev_k >= 1 else "none"
                errors.append(
                    f"Non-monotonic \\tag numbering in {display}: "
                    f"invalid sub-tag {c}-{k}{sub} after {prev_label}"
                )
            prev_k, prev_sub = k, sub


_SINGLE_TAG_ITEM_RE = re.compile(r"^((?:\d+[a-z]?|[ABC]|CAP|S\d+|H\d+))-(\d+)([a-z]?)$")


def validate_chapter_equation_tags(
    text: str,
    numeric_tags: list[tuple[str, int, str]],
    display: str,
    errors: list[str],
    *,
    manifest: dict | None = None,
) -> None:
    """Validate chapter equation tags, supporting 2-tier main + <details> folded derivations for any chapter.

    Always enforces:
    - uniform chapter prefix across all numeric tags in the file,
    - active mutually exclusive equation namespace (v3 90-group or v4 143-group via ``active_eq_prefix_pat``) when ``manifest`` is provided,
    - zero duplicate equation tags,
    - positive base numbers and zero orphan sub-tags (`c-ka` without base `c-k`).
    """
    if not numeric_tags and not ALL_TAG_RE.search(text):
        return
    # Expand any comma-grouped \tag{15-2, 15-3, 15-4} entries alongside standard single tags.
    expanded: list[tuple[str, int, str]] = []
    for raw in ALL_TAG_RE.findall(text):
        parts = [p.strip() for p in raw.split(",") if p.strip()]
        for part in parts:
            m = _SINGLE_TAG_ITEM_RE.fullmatch(part)
            if m:
                expanded.append((m.group(1), int(m.group(2)), m.group(3)))
    if not expanded:
        return
    prefixes = {c for c, _, _ in expanded}
    if len(prefixes) > 1:
        errors.append(f"Mixed chapter prefixes in \\tag of {display}: {sorted(prefixes)}")
        return
    if manifest is not None and _is_v3_or_v4_active(manifest):
        active_prefix_re = re.compile(rf"^(?:{_active_eq_prefix_pat(manifest)})$")
        for pref in sorted(prefixes):
            if not active_prefix_re.fullmatch(pref):
                errors.append(
                    f"Equation \\tag prefix {pref!r} outside active equation namespace in {display}"
                )
                return
    if len(expanded) != len(set(expanded)):
        errors.append(f"Duplicate equation \\tag in {display}")
        return
    bases = sorted({k for _, k, sub in expanded if sub == ""})
    if any(k < 1 for k in bases):
        errors.append(f"Non-positive base equation \\tag in {display}: {bases}")
        return
    base_set = set(bases)
    for c, k, sub in expanded:
        if sub and k not in base_set:
            errors.append(f"Orphan sub-tag {c}-{k}{sub} without base {c}-{k} in {display}")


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

TAG_RE = re.compile(r"\\tag\{((?:\d+[a-z]?|[ABC]|CAP|S\d+|H\d+))-(\d+)([a-z]?)\}")
ALL_TAG_RE = re.compile(r"\\tag\{([^}]+)\}")
EXERCISE_ANCHOR_RE = re.compile(r'<a\s+id="(e\d{2}[a-z]?-\d{2})"[^>]*></a>')
CAPSTONE_ANCHOR_RE = re.compile(r'<a\s+id="(cap-\d{2}[a-z]?)"[^>]*></a>')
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


_MATH_SPAN_RE = re.compile(r"\$\$.*?\$\$|(?<!\\)\$(?!\$)(?:\\.|[^\\\n$])+\$", re.S)


def check_markdown_relative_links(path: Path, text: str, display_path: str, errors: list[str]) -> None:
    """Verify every non-code, non-math relative Markdown link resolves on disk."""
    math_ranges = [(m.start(), m.end()) for m in _MATH_SPAN_RE.finditer(text)]
    ranges = _merge_ranges(code_block_ranges(text) + math_ranges)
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


def collect_handbook_anchors(research_dir: Path, manifest: dict) -> dict[str, set[str]]:
    """Collect valid `#sec-*` and `#ws-*` anchor IDs for all numbered research handbooks (`01..07_*.md`).

    Combines explicit `<a id|name="sec-...|ws-...">` tags with numbered Markdown headings
    (`^#{1,6} N(.M)*`) using the same `sec-<dotted-to-dash>` convention as `build_site.heading_id_for`.
    """
    anchors: dict[str, set[str]] = {}
    for hb in authored_research(manifest):
        fname = hb["file"]
        if not HB_NUMBERED_FILE_RE.fullmatch(fname):
            continue
        hb_path = research_dir / fname
        if not hb_path.is_file():
            anchors[fname] = set()
            continue
        masked = mask_fenced_code(hb_path.read_text(encoding="utf-8"))
        ids = set(HB_ANCHOR_TAG_RE.findall(masked))
        for num in HB_HEADING_NUM_RE.findall(masked):
            ids.add("sec-" + num.replace(".", "-"))
        anchors[fname] = ids
    return anchors


def _is_handbook_target(path: Path, rel_path: str, hb_files: set[str]) -> str | None:
    """Return handbook basename if `rel_path` targets a numbered handbook in the same language tree."""
    if not rel_path:
        return None
    base = Path(rel_path).name
    if base not in hb_files:
        return None
    # Skip cross-language switcher links (e.g. research/01_*.md -> ../research_en/01_*.md).
    parent_name = path.parent.name
    norm_rel = rel_path.replace("\\", "/")
    if parent_name == "research" and "research_en/" in norm_rel:
        return None
    if parent_name == "research_en" and "research/" in norm_rel:
        return None
    resolved_parent = (path.parent / rel_path).resolve().parent.name
    if resolved_parent not in {"research", "research_en"}:
        return None
    return base


def extract_deep_link_anchors(
    path: Path,
    text: str,
    hb_files: set[str],
) -> list[tuple[str, str, str]]:
    """Extract ordered `(kind, target_basename, fragment)` deep links to numbered HBs and `ecosystem.html`."""
    math_ranges = [(m.start(), m.end()) for m in _MATH_SPAN_RE.finditer(text)]
    ranges = _merge_ranges(code_block_ranges(text) + math_ranges)
    starts = [a for a, _ in ranges]
    ends = [b for _, b in ranges]
    found: list[tuple[str, str, str]] = []
    for match in MD_LINK_RE.finditer(text):
        if _inside_sorted_ranges(starts, ends, match.start()):
            continue
        target = match.group(1)
        if target.startswith(("http://", "https://", "mailto:", "#")):
            continue
        parsed = urlsplit(target)
        rel_path = parsed.path
        frag = parsed.fragment
        hb_base = _is_handbook_target(path, rel_path, hb_files)
        if hb_base is not None:
            found.append(("hb", hb_base, frag))
        elif Path(rel_path).name == "ecosystem.html":
            found.append(("ecosystem", "ecosystem.html", frag))
    return found


def collect_exercise_anchors(
    manifest: dict,
    *,
    english: bool = False,
    root: Path = ROOT,
) -> dict[str, set[str]]:
    """Collect valid ``#eXX-YY``, ``#cap-XX``, ``#sec-*``, and ``#ws-*`` anchor IDs for standalone exercise books."""
    anchors: dict[str, set[str]] = {}
    for ex_doc in authored_exercise_docs(manifest):
        ex_path = exercise_doc_path(ex_doc, english=english, root=root)
        fname = ex_path.name
        if not ex_path.is_file():
            anchors[fname] = set()
            continue
        masked = mask_fenced_code(ex_path.read_text(encoding="utf-8"))
        ids = set(EX_ANCHOR_TAG_RE.findall(masked))
        for num in HB_HEADING_NUM_RE.findall(masked):
            ids.add("sec-" + num.replace(".", "-"))
        anchors[fname] = ids
    return anchors


def _is_exercise_target(path: Path, rel_path: str, ex_files: set[str]) -> str | None:
    """Return exercise workbook basename if ``rel_path`` targets a same-language exercise book."""
    if not rel_path:
        return None
    base = Path(rel_path).name
    if base not in ex_files:
        return None
    parent_name = path.parent.name
    norm_rel = rel_path.replace("\\", "/")
    if parent_name in {"chapters", "exercises", "research"} and "exercises_en/" in norm_rel:
        return None
    if parent_name in {"chapters_en", "exercises_en", "research_en"} and "exercises/" in norm_rel:
        return None
    resolved_parent = (path.parent / rel_path).resolve().parent.name
    if resolved_parent not in {"exercises", "exercises_en"}:
        return None
    return base


def check_handbook_and_ecosystem_anchors(
    path: Path,
    text: str,
    display_path: str,
    hb_anchors: dict[str, set[str]],
    errors: list[str],
    *,
    valid_ecosystem_tabs: frozenset[str] = ECOSYSTEM_VALID_TABS,
    ex_anchors: dict[str, set[str]] | None = None,
    require_exercise_fragment: bool = False,
) -> dict[str, int]:
    """Validate that links to numbered HBs (`01..07_*.md`) carry valid `#sec-*`/`#ws-*` anchors,
    links to `ecosystem.html` carry valid `#tab-*` anchors, and links to standalone exercise
    workbooks (`exercises{,_en}/exXX_*.md`) carry valid `#eXX-01`/`#eXX-YY`/`#cap-XX` anchors.
    """
    stats = {
        "hb_bare": 0,
        "hb_invalid": 0,
        "hb_valid": 0,
        "eco_bare": 0,
        "eco_invalid": 0,
        "eco_valid": 0,
        "ex_bare": 0,
        "ex_invalid": 0,
        "ex_valid": 0,
    }
    hb_files = set(hb_anchors.keys())
    ex_files = set(ex_anchors.keys()) if ex_anchors else set()
    math_ranges = [(m.start(), m.end()) for m in _MATH_SPAN_RE.finditer(text)]
    ranges = _merge_ranges(code_block_ranges(text) + math_ranges)
    starts = [a for a, _ in ranges]
    ends = [b for _, b in ranges]

    for match in MD_LINK_RE.finditer(text):
        if _inside_sorted_ranges(starts, ends, match.start()):
            continue
        target = match.group(1)
        if target.startswith(("http://", "https://", "mailto:", "#")):
            continue
        parsed = urlsplit(target)
        rel_path = parsed.path
        frag = parsed.fragment

        hb_base = _is_handbook_target(path, rel_path, hb_files)
        if hb_base is not None:
            if not frag:
                stats["hb_bare"] += 1
                errors.append(
                    f"Bare handbook link missing #sec-*/#ws-* anchor in {display_path}: {target}"
                )
            elif not (frag.startswith("sec-") or frag.startswith("ws-")) or frag not in hb_anchors.get(hb_base, set()):
                stats["hb_invalid"] += 1
                errors.append(
                    f"Invalid handbook anchor #{frag} for {hb_base} in {display_path}: {target}"
                )
            else:
                stats["hb_valid"] += 1
            continue

        if Path(rel_path).name == "ecosystem.html":
            if not frag:
                stats["eco_bare"] += 1
                errors.append(
                    f"Bare ecosystem.html link missing #tab-* anchor in {display_path}: {target}"
                )
            elif not frag.startswith("tab-") or frag not in valid_ecosystem_tabs:
                stats["eco_invalid"] += 1
                errors.append(
                    f"Invalid ecosystem.html anchor #{frag} (valid: {sorted(valid_ecosystem_tabs)}) "
                    f"in {display_path}: {target}"
                )
            else:
                stats["eco_valid"] += 1
            continue

        if ex_anchors is not None:
            ex_base = _is_exercise_target(path, rel_path, ex_files)
            if ex_base is not None:
                if not frag:
                    stats["ex_bare"] += 1
                    if require_exercise_fragment:
                        errors.append(
                            f"Bare exercise workbook link missing #eXX-01/#eXX-YY anchor in {display_path}: {target}"
                        )
                elif frag not in ex_anchors.get(ex_base, set()):
                    stats["ex_invalid"] += 1
                    errors.append(
                        f"Invalid exercise anchor #{frag} for {ex_base} in {display_path}: {target}"
                    )
                else:
                    stats["ex_valid"] += 1

    return stats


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
        self._ssot_stack: list[dict[str, object]] = []
        self.toc_sub_texts: list[str] = []
        self.main_content_ids = 0
        self.skip_links: list[str] = []
        self.sidebar_drawers = 0
        self.audio_tags: list[dict[str, str | None]] = []
        self.autoplay_elements: list[str] = []
        self.external_asset_urls: list[tuple[str, str]] = []
        self.exercise_ids: set[str] = set()
        self.prompt_exercise_ids: set[str] = set()
        self.figure_ids: set[str] = set()
        self.paper_figure_ids: set[str] = set()
        self.equation_ids: set[str] = set()
        self.ssot_count_elements: list[tuple[str, str | None, str]] = []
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
        if re.fullmatch(r"q-e\d{2}[a-z]?-\d{2}", elem_id):
            self.prompt_exercise_ids.add(elem_id)
        if t == "figure" and re.fullmatch(r"fig-\d+[a-z]?", elem_id):
            self.figure_ids.add(elem_id)
        if t == "figure" and re.fullmatch(r"fig-pf-[A-Za-z0-9_-]+", elem_id, re.I):
            self.paper_figure_ids.add(elem_id)
        if re.fullmatch(r"eq-(?:\d+[a-z]?|[abc]|cap|s\d+|h\d+)-\d+[a-z]?", elem_id, re.I):
            self.equation_ids.add(elem_id)

        if "data-ssot-count" in attr_map and (attr_map.get("data-ssot-count") or "").strip():
            self._ssot_stack.append(
                {
                    "tag": t,
                    "depth": 1,
                    "key": (attr_map.get("data-ssot-count") or "").strip(),
                    "explicit": attr_map.get("data-ssot-value"),
                    "chunks": [],
                }
            )
        elif self._ssot_stack:
            for item in self._ssot_stack:
                if item["tag"] == t:
                    item["depth"] = int(item["depth"]) + 1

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
        if self._ssot_stack:
            for idx in range(len(self._ssot_stack) - 1, -1, -1):
                item = self._ssot_stack[idx]
                if item["tag"] == t:
                    item["depth"] = int(item["depth"]) - 1
                    if int(item["depth"]) <= 0:
                        finished = self._ssot_stack.pop(idx)
                        chunks = finished["chunks"]
                        text_val = "".join(chunks) if isinstance(chunks, list) else ""
                        self.ssot_count_elements.append(
                            (
                                str(finished["key"]),
                                None if finished["explicit"] is None else str(finished["explicit"]),
                                text_val.strip(),
                            )
                        )
                    break

    def handle_data(self, data: str) -> None:
        if self._skip_stack:
            return
        if self._in_toc_sub_depth > 0 and data.strip():
            self.toc_sub_texts.append(data)
        if self._ssot_stack:
            for item in self._ssot_stack:
                chunks = item["chunks"]
                if isinstance(chunks, list):
                    chunks.append(data)


def load_counts_ssot_flat(root: Path = ROOT, manifest: dict | None = None) -> dict[str, int]:
    """Flatten integer count keys & semantic aliases from ``schema/counts_ssot.json``."""
    ssot_path = Path(root) / "schema" / "counts_ssot.json"
    if not ssot_path.is_file():
        return {}
    try:
        data = strict_json_loads(ssot_path.read_bytes())
    except Exception:
        return {}
    if not isinstance(data, dict):
        return {}
    flat: dict[str, int] = {}
    leaf_counts: dict[str, list[int]] = {}

    def _walk(node: object, prefix: str) -> None:
        if not isinstance(node, dict):
            return
        for k, v in node.items():
            full = f"{prefix}.{k}" if prefix else str(k)
            if isinstance(v, int) and not isinstance(v, bool):
                flat[full] = v
                leaf_counts.setdefault(str(k), []).append(v)
            elif isinstance(v, dict):
                _walk(v, full)

    _walk(data, "")
    for leaf, vals in leaf_counts.items():
        if len(vals) == 1 and leaf not in flat:
            flat[leaf] = vals[0]
    for alias, val in build_site.build_ssot_count_map(data, manifest=manifest).items():
        flat.setdefault(alias, val)
    return flat


def verify_data_ssot_counts(
    rel: str,
    ssot_elements: list[tuple[str, str | None, str]],
    counts_flat: dict[str, int],
    errors: list[str],
) -> None:
    """Reconcile HTML ``data-ssot-count`` elements against ``schema/counts_ssot.json``."""
    if not ssot_elements:
        return
    if not counts_flat:
        errors.append(
            f"{rel}: found data-ssot-count attributes but schema/counts_ssot.json is missing or empty"
        )
        return
    for key, explicit_val, text_val in ssot_elements:
        if key not in counts_flat:
            errors.append(f"{rel}: unknown data-ssot-count key {key!r} not in schema/counts_ssot.json")
            continue
        expected = counts_flat[key]
        raw_display = explicit_val.strip() if explicit_val is not None else text_val.strip()
        m_num = re.search(r"\d[\d,]*", raw_display)
        if not m_num:
            errors.append(
                f"{rel}: data-ssot-count={key!r} has non-numeric value {raw_display!r} (expected {expected})"
            )
            continue
        actual = int(m_num.group(0).replace(",", ""))
        if actual != expected:
            errors.append(
                f"{rel}: data-ssot-count={key!r} mismatch: HTML={actual} != schema/counts_ssot.json={expected}"
            )


def _site_extra_subdir_htmls(site_dir: Path) -> list[Path]:
    """Collect HTML pages under dynamic v3 subdirectories (ecosystem/, extensions/, docs/extensions/, capstones/)."""
    paths: list[Path] = []
    for sub in (
        site_dir / "ecosystem",
        site_dir / "extensions",
        site_dir / "docs" / "extensions",
        site_dir / "capstones",
    ):
        if sub.is_dir():
            paths.extend(sorted(sub.glob("*.html")))
    return paths


def _count_site_audio_tags(site_dir: Path) -> tuple[int, int]:
    total = 0
    inline_samples = 0
    if not site_dir.is_dir():
        return 0, 0
    html_paths = (
        sorted(site_dir.glob("*.html"))
        + sorted((site_dir / "research").glob("*.html"))
        + _site_extra_subdir_htmls(site_dir)
    )
    for hp in html_paths:
        ins = SiteDomInspector()
        ins.feed(hp.read_text(encoding="utf-8"))
        ins.close()
        for attrs in ins.audio_tags:
            total += 1
            if "audio-sample" in (attrs.get("class") or "").split():
                inline_samples += 1
    return total, inline_samples


def check_legacy_redirects(
    site_dir: Path,
    errors: list[str],
    *,
    english: bool,
    redirect_spec: dict | None = None,
    manifest: dict | None = None,
) -> None:
    """Old bookmarks have no inbound links, so validate every redirect and fragment target independently."""
    from scripts.legacy_redirects import verify_site_legacy_redirects

    verify_site_legacy_redirects(site_dir, errors, english=english, spec=redirect_spec, manifest=manifest)


def verify_site_contract(
    site_dir: Path,
    manifest: dict,
    expected_digest: str,
    errors: list[str],
    *,
    chapters_md_dir: Path | None = None,
    peer_site_dir: Path | None = None,
    expected_min_eq_anchors: int | None = None,
    check_audio_wav_inventory: bool = False,
    root: Path = ROOT,
) -> None:
    """Enforce manifest-driven HTML, accessibility, audio, offline, and anchor contracts for a built site."""
    floors = effective_quality_floors(manifest)
    min_eq_anchors = (
        floors["min_equations"] if expected_min_eq_anchors is None else expected_min_eq_anchors
    )
    site_label = site_dir.relative_to(root).as_posix() if site_dir.is_relative_to(root) else site_dir.name
    is_en_site = site_dir.name == "site_en"
    md_dir = chapters_md_dir or (root / ("chapters_en" if is_en_site else "chapters"))
    hb_md_dir = root / "codes" / "chapters" / "ch00" / ("research_en" if is_en_site else "research")

    chapters = authored_chapters(manifest)
    exercise_docs = authored_exercise_docs(manifest)
    handbooks = authored_research(manifest)
    if len(chapters) < floors["min_chapters"]:
        errors.append(
            f"{site_label}: manifest authored chapters={len(chapters)}, expected >= {floors['min_chapters']}"
        )
    if len(handbooks) < floors["min_research_handbooks"]:
        errors.append(
            f"{site_label}: manifest authored research={len(handbooks)}, expected >= {floors['min_research_handbooks']}"
        )

    expected_exercise_ids: set[str] = set()
    expected_md_wav_refs = 0
    referenced_wav_rels: set[str] = set()
    for ch in chapters:
        md_path = md_dir / ch["file"]
        if md_path.is_file():
            md_text = md_path.read_text(encoding="utf-8")
            expected_exercise_ids.update(EXERCISE_ANCHOR_RE.findall(md_text))
            wav_hits = extract_markdown_wav_links(md_path, md_text, root=root)
            expected_md_wav_refs += len(wav_hits)
            referenced_wav_rels.update(wav_hits)
    for ex_doc in exercise_docs:
        ex_path = exercise_doc_path(ex_doc, english=is_en_site, root=root)
        if ex_path.is_file():
            ex_text = ex_path.read_text(encoding="utf-8")
            expected_exercise_ids.update(EXERCISE_ANCHOR_RE.findall(ex_text))
            wav_hits = extract_markdown_wav_links(ex_path, ex_text, root=root)
            expected_md_wav_refs += len(wav_hits)
            referenced_wav_rels.update(wav_hits)
    for hb in handbooks:
        hb_path = hb_md_dir / hb["file"]
        if hb_path.is_file():
            hb_hits = extract_markdown_wav_links(hb_path, hb_path.read_text(encoding="utf-8"), root=root)
            expected_md_wav_refs += len(hb_hits)
            referenced_wav_rels.update(hb_hits)
    if _is_v3_or_v4_active(manifest):
        ex_doc_files = {exercise_doc_path(d, english=is_en_site, root=root).resolve() for d in exercise_docs}
        cap_md = (root / ("exercises_en" if is_en_site else "exercises") / "capstones.md")
        if cap_md.is_file() and cap_md.resolve() not in ex_doc_files:
            cap_hits = extract_markdown_wav_links(cap_md, cap_md.read_text(encoding="utf-8"), root=root)
            expected_md_wav_refs += len(cap_hits)
            referenced_wav_rels.update(cap_hits)
        for ep in build_site._collect_v3_extra_pages(manifest, english=is_en_site, root=root):
            ep_path = ep["src_path"]
            if ep_path.is_file():
                ep_hits = extract_markdown_wav_links(ep_path, ep_path.read_text(encoding="utf-8"), root=root)
                expected_md_wav_refs += len(ep_hits)
                referenced_wav_rels.update(ep_hits)

    if check_audio_wav_inventory:
        ref_synth_wavs = {r for r in referenced_wav_rels if r.startswith("codes/chapters/") and r.endswith(".wav")}
        ref_real_voice_wavs = {r for r in referenced_wav_rels if r.startswith("assets/audio/real_voice/") and r.endswith(".wav")}
        ref_v2_wavs = {r for r in referenced_wav_rels if r.startswith("assets/audio/v2/") and r.endswith(".wav")}
        ref_real_bench_ogg = {r for r in referenced_wav_rels if r.startswith("assets/audio/real_bench/") and r.endswith(".ogg")}
        ref_unknown_wavs = sorted(
            referenced_wav_rels - ref_synth_wavs - ref_real_voice_wavs - ref_v2_wavs - ref_real_bench_ogg
        )
        if ref_unknown_wavs:
            errors.append(f"Unrecognized audio reference paths (expected .wav or assets/audio/real_bench/*.ogg): {ref_unknown_wavs[:5]}")
        if ref_real_bench_ogg:
            rb_manifest_path = root / "assets" / "audio" / "real_bench" / "MANIFEST_REAL.json"
            if not rb_manifest_path.is_file():
                errors.append(
                    f"Missing assets/audio/real_bench/MANIFEST_REAL.json for .ogg clips: {sorted(ref_real_bench_ogg)[:5]}"
                )
            else:
                rb_manifest = strict_json_loads(rb_manifest_path.read_bytes())
                rb_clips = rb_manifest.get("clips", []) if isinstance(rb_manifest, dict) else []
                rb_by_path: dict[str, dict] = {}
                for clip in rb_clips:
                    if isinstance(clip, dict) and clip.get("path"):
                        rb_by_path[str(clip["path"])] = clip
                unlisted_ogg = sorted(ref_real_bench_ogg - set(rb_by_path.keys()))
                if unlisted_ogg:
                    errors.append(
                        f"Referenced real_bench .ogg clip not listed in MANIFEST_REAL.json: {unlisted_ogg[:5]}"
                    )
                for rel in sorted(ref_real_bench_ogg & set(rb_by_path.keys())):
                    clip = rb_by_path[rel]
                    fpath = root / rel
                    if not fpath.is_file() or fpath.stat().st_size <= 0:
                        errors.append(f"Missing/empty real_bench .ogg clip: {rel}")
                        continue
                    expected_bytes = clip.get("bytes")
                    if expected_bytes is not None and fpath.stat().st_size != int(expected_bytes):
                        errors.append(
                            f"real_bench .ogg byte size mismatch for {rel}: {fpath.stat().st_size} != {expected_bytes}"
                        )
                    expected_sha = clip.get("sha256")
                    if expected_sha:
                        actual_sha = hashlib.sha256(fpath.read_bytes()).hexdigest()
                        if actual_sha != expected_sha:
                            errors.append(
                                f"real_bench .ogg SHA-256 mismatch for {rel}: {actual_sha} != {expected_sha}"
                            )
        wav_files = sorted((root / "codes" / "chapters").glob("ch*/audio/*.wav"))
        if len(wav_files) < floors["min_audio_wavs"]:
            errors.append(
                f"Expected >= {floors['min_audio_wavs']} audio WAV files under codes/chapters/ch*/audio/, "
                f"found {len(wav_files)}"
            )
        actual_wav_rels = {p.relative_to(root).as_posix() for p in wav_files}
        missing_wavs = sorted(ref_synth_wavs - actual_wav_rels)
        orphan_wavs = sorted((actual_wav_rels - ref_synth_wavs) - LEGACY_V2_SUPERSEDED_SYNTH_WAVS)
        if missing_wavs or orphan_wavs:
            errors.append(
                f"Audio WAV inventory mismatch vs chapter references "
                f"(missing={missing_wavs[:5]}, unreferenced={orphan_wavs[:5]})"
            )
        empty_wavs = [p.relative_to(root).as_posix() for p in wav_files if p.stat().st_size <= 44]
        if empty_wavs:
            errors.append(f"Empty/corrupt audio WAV files: {empty_wavs[:5]}")
        v2_dir = root / "assets/audio/v2"
        v2_manifest_path = v2_dir / "MANIFEST_V2.json"
        v2_disk_wavs: list[Path] = []
        if ref_v2_wavs or v2_dir.is_dir():
            v2_disk_wavs = sorted(
                p for sub in ("hero", "scenes") if (v2_dir / sub).is_dir() for p in (v2_dir / sub).glob("*.wav")
            )
            if not v2_manifest_path.is_file():
                errors.append(
                    f"Missing assets/audio/v2/MANIFEST_V2.json for Audio Pack v2 clips: "
                    f"{sorted(ref_v2_wavs)[:5]}"
                )
            else:
                v2_manifest = json.loads(v2_manifest_path.read_text(encoding="utf-8"))
                v2_clips = [
                    c for c in v2_manifest.get("clips", []) if str(c.get("path", "")).startswith("assets/audio/v2/")
                ]
                allowed_v2 = {str(c["path"]) for c in v2_clips if c.get("path")}
                unlisted_v2 = sorted(ref_v2_wavs - allowed_v2)
                if unlisted_v2:
                    errors.append(
                        f"Referenced Audio Pack v2 WAV not listed in MANIFEST_V2.json: {unlisted_v2[:5]}"
                    )
                disk_v2_rels = {p.relative_to(root).as_posix() for p in v2_disk_wavs}
                orphan_v2 = sorted(disk_v2_rels - allowed_v2)
                if orphan_v2:
                    errors.append(
                        f"Orphan Audio Pack v2 WAV on disk not listed in MANIFEST_V2.json: {orphan_v2[:5]}"
                    )
                for clip in v2_clips:
                    rel = str(clip.get("path", ""))
                    fpath = root / rel
                    if not fpath.is_file() or fpath.stat().st_size <= 44:
                        errors.append(f"Missing/empty Audio Pack v2 WAV file: {rel}")
                        continue
                    expected_bytes = clip.get("bytes")
                    if expected_bytes is not None and fpath.stat().st_size != int(expected_bytes):
                        errors.append(
                            f"Audio Pack v2 WAV byte size mismatch for {rel}: "
                            f"{fpath.stat().st_size} != {expected_bytes}"
                        )
                    expected_sha = clip.get("sha256")
                    if expected_sha:
                        actual_sha = hashlib.sha256(fpath.read_bytes()).hexdigest()
                        if actual_sha != expected_sha:
                            errors.append(
                                f"Audio Pack v2 WAV SHA-256 mismatch for {rel}: "
                                f"{actual_sha} != {expected_sha}"
                            )
        rv_dir = root / "assets/audio/real_voice"
        manifest_path = rv_dir / "MANIFEST.json"
        if ref_real_voice_wavs or rv_dir.is_dir():
            if not manifest_path.is_file():
                errors.append(
                    f"Missing assets/audio/real_voice/MANIFEST.json for real-voice clips: "
                    f"{sorted(ref_real_voice_wavs)[:5]}"
                )
            else:
                rv_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                clips = rv_manifest.get("clips", [])
                allowed_real_voice = {
                    "assets/audio/real_voice/" + c["file"] for c in clips if c.get("file")
                }
                dl_dir = rv_dir / "downloaded"
                for src_json in ("speech_sources.json", "scene_sources.json"):
                    src_path = dl_dir / src_json
                    if src_path.is_file():
                        src_data = json.loads(src_path.read_text(encoding="utf-8"))
                        for c in src_data.get("clips", []):
                            if c.get("file"):
                                allowed_real_voice.add("assets/audio/real_voice/downloaded/" + c["file"])
                unlisted_real_voice = sorted(ref_real_voice_wavs - allowed_real_voice)
                if unlisted_real_voice:
                    errors.append(
                        f"Referenced real-voice WAV not listed in MANIFEST.json: "
                        f"{unlisted_real_voice[:5]}"
                    )
                disk_rv_wavs = {
                    "assets/audio/real_voice/" + p.name for p in rv_dir.glob("*.wav")
                }
                orphan_rv_wavs = sorted(disk_rv_wavs - allowed_real_voice)
                if orphan_rv_wavs:
                    errors.append(
                        f"Orphan real-voice WAV on disk not listed in MANIFEST.json: "
                        f"{orphan_rv_wavs[:5]}"
                    )
                for clip in clips:
                    fname = clip.get("file", "")
                    rel = f"assets/audio/real_voice/{fname}"
                    fpath = root / rel
                    lic = str(clip.get("license", ""))
                    attr = str(clip.get("attribution", "")).strip()
                    if not ("Public Domain" in lic or "CC0" in lic):
                        errors.append(f"Real-voice clip {rel} lacks CC0/Public Domain license: {lic!r}")
                    if not attr:
                        errors.append(f"Real-voice clip {rel} lacks attribution in MANIFEST.json")
                    if not fpath.is_file() or fpath.stat().st_size <= 44:
                        errors.append(f"Missing/empty real-voice WAV file: {rel}")
                        continue
                    expected_bytes = clip.get("bytes")
                    if expected_bytes is not None and fpath.stat().st_size != int(expected_bytes):
                        errors.append(
                            f"Real-voice WAV byte size mismatch for {rel}: "
                            f"{fpath.stat().st_size} != {expected_bytes}"
                        )
                    expected_sha = clip.get("sha256")
                    if expected_sha:
                        actual_sha = hashlib.sha256(fpath.read_bytes()).hexdigest()
                        if actual_sha != expected_sha:
                            errors.append(
                                f"Real-voice WAV SHA-256 mismatch for {rel}: "
                                f"{actual_sha} != {expected_sha}"
                            )
        bundled_wav_total = (
            len(wav_files)
            + (len(list(rv_dir.glob("*.wav"))) if rv_dir.is_dir() else 0)
            + (len(list((rv_dir / "downloaded").glob("*.wav"))) if (rv_dir / "downloaded").is_dir() else 0)
            + len(v2_disk_wavs)
        )
        if bundled_wav_total < floors["min_bundled_audio_wavs"]:
            errors.append(
                f"Expected >= {floors['min_bundled_audio_wavs']} total bundled WAV files "
                f"(synth + real_voice + v2), found {bundled_wav_total}"
            )

    if not (site_dir / "index.html").is_file():
        errors.append(f"Missing landing page: {site_label}/index.html")

    expected_pages: list[Path] = []
    expected_ch_names: set[str] = set()
    for ch in chapters:
        expected_ch_names.add(ch["html"])
        expected_pages.append(site_dir / ch["html"])
    for ex_doc in exercise_docs:
        if ex_doc.get("html"):
            expected_ch_names.add(ex_doc["html"])
            expected_pages.append(site_dir / ex_doc["html"])
    expected_rs_names: set[str] = set()
    for hb in handbooks:
        expected_rs_names.add(hb["html"])
        expected_pages.append(site_dir / "research" / hb["html"])

    if site_dir.is_dir():
        from scripts.legacy_redirects import load_redirect_spec

        redirect_spec = load_redirect_spec(manifest=manifest)
        check_legacy_redirects(site_dir, errors, english=is_en_site, redirect_spec=redirect_spec, manifest=manifest)
        legacy_redirects = set(redirect_spec["active_redirects"])
        standalone_pages = {"index.html", "00_overview.html", "labs.html", "ecosystem.html", "glossary.html"}
        if (site_dir / "architectures.html").is_file():
            standalone_pages.add("architectures.html")
        cap_src_exists = (root / ("exercises_en" if is_en_site else "exercises") / "capstones.md").is_file()
        if (site_dir / "capstones.html").is_file() or (_is_v3_or_v4_active(manifest) and cap_src_exists):
            standalone_pages.add("capstones.html")
        arch_cfg = active_architecture(manifest)
        for key in ("extension_pages", "ecosystem_pages"):
            raw_list = arch_cfg.get(key) if isinstance(arch_cfg, dict) else None
            if isinstance(raw_list, list):
                for entry in raw_list:
                    if isinstance(entry, str) and entry.endswith(".html") and "/" not in entry:
                        if (site_dir / entry).is_file():
                            standalone_pages.add(entry)
        for elective_html in sorted(site_dir.glob("elective_*.html")):
            standalone_pages.add(elective_html.name)
        for sp in sorted(standalone_pages):
            if not (site_dir / sp).is_file():
                errors.append(f"Missing standalone site page: {site_label}/{sp}")
        actual_ch_names = (
            {p.name for p in site_dir.glob("*.html")}
            - legacy_redirects
            - (standalone_pages - expected_ch_names)
        )
        if actual_ch_names != expected_ch_names:
            missing = sorted(expected_ch_names - actual_ch_names)
            extra = sorted(actual_ch_names - expected_ch_names)
            errors.append(
                f"{site_label}/ HTML chapter inventory differs from manifest ({len(expected_ch_names)}) "
                f"(actual={len(actual_ch_names)}, missing={missing[:5]}, extra={extra[:5]})"
            )
        rs_dir = site_dir / "research"
        actual_rs_names = {p.name for p in rs_dir.glob("*.html")} if rs_dir.is_dir() else set()
        if actual_rs_names != expected_rs_names:
            missing = sorted(expected_rs_names - actual_rs_names)
            extra = sorted(actual_rs_names - expected_rs_names)
            errors.append(
                f"{site_label}/research/ HTML inventory differs from manifest ({len(expected_rs_names)}) "
                f"(actual={len(actual_rs_names)}, missing={missing[:5]}, extra={extra[:5]})"
            )
        extra_subdir_pages = _site_extra_subdir_htmls(site_dir)
    else:
        errors.append(f"Missing built site directory: {site_label}/")
        return

    pages_to_inspect = (
        list(expected_pages)
        + [site_dir / sp for sp in sorted(standalone_pages - expected_ch_names) if (site_dir / sp).is_file()]
        + extra_subdir_pages
    )
    counts_ssot_flat = load_counts_ssot_flat(root=root, manifest=manifest)

    total_audio_tags = 0
    inline_audio_sample_tags = 0
    total_table_wraps = 0
    total_th_scope_col = 0
    all_exercise_ids: set[str] = set()
    all_figure_ids: set[str] = set()
    all_equation_ids: set[str] = set()

    for html_path in pages_to_inspect:
        rel = html_path.relative_to(root).as_posix()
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
        verify_data_ssot_counts(rel, inspector.ssot_count_elements, counts_ssot_flat, errors)
        if inspector.thead_th_without_scope:
            errors.append(
                f"{inspector.thead_th_without_scope} <thead> <th> cell(s) missing scope='col' in {rel}"
            )
        for toc_text in inspector.toc_sub_texts:
            if LITERAL_ENTITY_RE.search(toc_text):
                errors.append(f"Literal HTML entity in .toc-sub of {rel}: {toc_text!r}")

        for audio_attrs in inspector.audio_tags:
            total_audio_tags += 1
            if "audio-sample" in (audio_attrs.get("class") or "").split():
                inline_audio_sample_tags += 1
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

    if inline_audio_sample_tags < floors["min_site_audio_players"]:
        errors.append(
            f"{site_label}/ inline .audio-sample tags={inline_audio_sample_tags}, "
            f"expected >= {floors['min_site_audio_players']}"
        )
    if inline_audio_sample_tags != expected_md_wav_refs:
        errors.append(
            f"{site_label}/ inline .audio-sample tags={inline_audio_sample_tags} != "
            f"chapter WAV links={expected_md_wav_refs}"
        )
    if total_audio_tags <= inline_audio_sample_tags:
        errors.append(
            f"{site_label}/ total <audio> tags={total_audio_tags} missing Course Home audition players "
            f"(inline={inline_audio_sample_tags})"
        )
    if peer_site_dir is not None and peer_site_dir.is_dir():
        peer_total, peer_inline = _count_site_audio_tags(peer_site_dir)
        if (total_audio_tags, inline_audio_sample_tags) != (peer_total, peer_inline):
            errors.append(
                f"{site_label}/ <audio> parity mismatch vs {peer_site_dir.name}/: "
                f"{(total_audio_tags, inline_audio_sample_tags)} != {(peer_total, peer_inline)}"
            )
    if len(all_exercise_ids) < floors["min_exercises"] or all_exercise_ids != expected_exercise_ids:
        missing_ex = sorted(expected_exercise_ids - all_exercise_ids)
        extra_ex = sorted(all_exercise_ids - expected_exercise_ids)
        errors.append(
            f"{site_label}/ id='eXX-YY' anchors={len(all_exercise_ids)} vs markdown={len(expected_exercise_ids)} "
            f"(min={floors['min_exercises']}, missing={missing_ex[:5]}, extra={extra_ex[:5]})"
        )
    expected_fig_ids = set(manifest_figure_html_ids(manifest))
    if len(expected_fig_ids) < floors["min_figures"] or all_figure_ids != expected_fig_ids:
        missing = sorted(expected_fig_ids - all_figure_ids)
        extra = sorted(all_figure_ids - expected_fig_ids)
        errors.append(
            f"{site_label}/ <figure id='fig-N'> count={len(all_figure_ids)}, expected {len(expected_fig_ids)} "
            f"(missing={missing[:5]}, extra={extra[:5]})"
        )
    if len(all_equation_ids) < min_eq_anchors:
        errors.append(
            f"{site_label}/ unique id='eq-*' anchors={len(all_equation_ids)}, expected >= {min_eq_anchors}"
        )
    if total_table_wraps == 0:
        errors.append(f"{site_label}/ missing .table-wrap accessible table wrappers")
    if total_th_scope_col == 0:
        errors.append(f"{site_label}/ missing <th scope='col'> table header cells")

    from scripts import site_search
    site_search.verify_search_assets(
        site_dir,
        manifest,
        english=is_en_site,
        root=root,
        errors=errors,
    )


def _count_outline_bookmarks(outline: object) -> int:
    if not isinstance(outline, list):
        return 0
    total = 0
    for item in outline:
        if isinstance(item, list):
            total += _count_outline_bookmarks(item)
        else:
            total += 1
    return total


def _verify_local_pdf_matches_release_manifest(
    pdf_path: Path,
    manifest_path: Path,
) -> tuple[bool, str]:
    """Check whether ``pdf_path`` matches a verified local entry (bytes + SHA-256) in ``PDF_MANIFEST.json``."""
    if not manifest_path.is_file():
        return False, f"missing {manifest_path}"
    try:
        data = strict_json_loads(manifest_path.read_bytes())
    except Exception as exc:
        return False, f"invalid JSON in {manifest_path}: {exc}"
    if not isinstance(data, dict) or not isinstance(data.get("volumes"), list):
        return False, f"{manifest_path} missing 'volumes' list"
    match: dict | None = None
    for entry in data["volumes"]:
        if isinstance(entry, dict) and str(entry.get("file") or "") == pdf_path.name:
            match = entry
            break
    if match is None:
        return False, f"{pdf_path.name} not listed in {manifest_path.name}"
    expected_bytes = match.get("bytes")
    expected_sha = match.get("sha256")
    if not isinstance(expected_bytes, int) or isinstance(expected_bytes, bool) or expected_bytes <= 0:
        return False, f"invalid bytes for {pdf_path.name} in {manifest_path.name}"
    if not isinstance(expected_sha, str) or not SHA256_HEX_RE.fullmatch(expected_sha):
        return False, f"invalid sha256 for {pdf_path.name} in {manifest_path.name}"
    actual_bytes = pdf_path.stat().st_size
    if actual_bytes != expected_bytes:
        return False, f"byte size mismatch ({actual_bytes} != {expected_bytes})"
    actual_sha = hashlib.sha256(pdf_path.read_bytes()).hexdigest()
    if actual_sha != expected_sha:
        return False, f"SHA-256 mismatch ({actual_sha[:12]} != {expected_sha[:12]})"
    return True, "ok"


def verify_pdf_release_manifest(
    manifest: dict,
    errors: list[str],
    *,
    english: bool = False,
    root: Path = ROOT,
    manifest_path: Path | None = None,
) -> int:
    """Strictly validate ``dist/PDF_MANIFEST.json`` schema, volume coverage, bytes/SHA-256, and Release URLs."""
    mpath = manifest_path or (Path(root) / "dist" / "PDF_MANIFEST.json")
    disp = mpath.relative_to(root).as_posix() if mpath.is_relative_to(root) else str(mpath)
    if not mpath.is_file():
        errors.append(f"Missing PDF release manifest: {disp}")
        return 0
    try:
        data = strict_json_loads(mpath.read_bytes())
    except Exception as exc:
        errors.append(f"Failed to parse {disp}: {exc}")
        return 0
    if not isinstance(data, dict):
        errors.append(f"{disp}: top-level JSON must be an object")
        return 0

    schema_version = data.get("schema_version")
    if not isinstance(schema_version, str) or not schema_version.strip():
        errors.append(f"{disp}: missing or invalid 'schema_version'")

    manifest_mode = data.get("mode")
    if manifest_mode not in {"local", "release-manifest"}:
        errors.append(
            f"{disp}: invalid 'mode'={manifest_mode!r} (expected 'local' or 'release-manifest')"
        )

    volumes = data.get("volumes")
    if not isinstance(volumes, list) or not volumes:
        errors.append(f"{disp}: 'volumes' must be a non-empty JSON list")
        return 0

    declared_count = data.get("count")
    if declared_count is not None:
        if (
            not isinstance(declared_count, int)
            or isinstance(declared_count, bool)
            or declared_count != len(volumes)
        ):
            errors.append(
                f"{disp}: 'count'={declared_count!r} != len(volumes)={len(volumes)}"
            )

    target_lang = "en" if english else "zh"
    active_vols = active_pdf_volume_keys(manifest)
    seen_files: set[str] = set()
    seen_ids: set[str] = set()
    covered_target_vols: set[str] = set()
    dist_dir = Path(root) / "dist"

    for idx, entry in enumerate(volumes):
        if not isinstance(entry, dict):
            errors.append(f"{disp}: volumes[{idx}] must be a JSON object")
            continue
        eid = str(entry.get("id") or f"index-{idx}")
        if entry.get("id") is not None:
            if eid in seen_ids:
                errors.append(f"{disp}: duplicate volume id {eid!r}")
            seen_ids.add(eid)

        fname = entry.get("file")
        if (
            not isinstance(fname, str)
            or not fname.strip()
            or "/" in fname
            or "\\" in fname
            or ".." in fname
            or not fname.endswith(".pdf")
        ):
            errors.append(f"{disp}: volumes[{idx}] ({eid}) has invalid 'file'={fname!r}")
            fname_str = ""
        else:
            fname_str = fname.strip()
            if fname_str in seen_files:
                errors.append(f"{disp}: duplicate PDF file entry {fname_str!r}")
            seen_files.add(fname_str)

        lang = entry.get("lang")
        if lang not in {"zh", "en"}:
            errors.append(f"{disp}: {eid} has invalid 'lang'={lang!r} (expected 'zh' or 'en')")

        vol_key = entry.get("volume")
        if not isinstance(vol_key, str) or not vol_key.strip():
            errors.append(f"{disp}: {eid} missing required 'volume' key")
            vol_key_str = ""
        else:
            vol_key_str = vol_key.strip()
            role = str(entry.get("role") or "volume")
            if lang == target_lang and role != "compat_default":
                covered_target_vols.add(vol_key_str)

        gates = pdf_volume_gates(manifest, vol_key_str) if vol_key_str else {
            "min_pages": EXPECTED_PDF_MIN_PAGES,
            "max_bytes": int(manifest.get("pdf_max_bytes") or 52428800),
        }
        min_pages = int(gates.get("min_pages", EXPECTED_PDF_MIN_PAGES))
        max_pages = gates.get("max_pages")
        max_bytes = int(gates.get("max_bytes", int(manifest.get("pdf_max_bytes") or 52428800)))

        sha_val = entry.get("sha256")
        sha_ok = isinstance(sha_val, str) and bool(SHA256_HEX_RE.fullmatch(sha_val))
        if not sha_ok:
            errors.append(f"{disp}: {eid} has invalid 64-hex 'sha256'={sha_val!r}")

        bytes_val = entry.get("bytes")
        bytes_ok = isinstance(bytes_val, int) and not isinstance(bytes_val, bool) and bytes_val > 0
        if not bytes_ok:
            errors.append(f"{disp}: {eid} has invalid positive integer 'bytes'={bytes_val!r}")
        elif bytes_val >= max_bytes:
            errors.append(
                f"{disp}: {eid} exceeds volume max_bytes ({bytes_val} >= {max_bytes})"
            )

        pages_val = entry.get("pages")
        if not isinstance(pages_val, int) or isinstance(pages_val, bool):
            errors.append(f"{disp}: {eid} has invalid integer 'pages'={pages_val!r}")
        else:
            if pages_val < min_pages:
                errors.append(
                    f"{disp}: {eid} pages={pages_val} < min_pages={min_pages} (volume={vol_key_str!r})"
                )
            if isinstance(max_pages, int) and not isinstance(max_pages, bool) and pages_val > max_pages:
                errors.append(
                    f"{disp}: {eid} pages={pages_val} > max_pages={max_pages} (volume={vol_key_str!r})"
                )

        src_digest = entry.get("source_digest")
        if not isinstance(src_digest, str) or len(src_digest.strip()) < 8:
            errors.append(f"{disp}: {eid} missing or invalid 'source_digest'={src_digest!r}")

        build_date = entry.get("build_date")
        if not isinstance(build_date, str) or not ISO_DATE_RE.fullmatch(build_date.strip()):
            errors.append(f"{disp}: {eid} missing or invalid ISO 'build_date'={build_date!r}")

        local_pdf = dist_dir / fname_str if fname_str else None
        if manifest_mode == "local":
            if local_pdf is None or not local_pdf.is_file():
                errors.append(f"{disp}: mode='local' missing PDF on disk: dist/{fname_str}")
            else:
                actual_bytes = local_pdf.stat().st_size
                if bytes_ok and actual_bytes != bytes_val:
                    errors.append(
                        f"{disp}: local byte size mismatch for dist/{fname_str}: "
                        f"disk={actual_bytes} != manifest={bytes_val}"
                    )
                if sha_ok:
                    actual_sha = hashlib.sha256(local_pdf.read_bytes()).hexdigest()
                    if actual_sha != sha_val:
                        errors.append(
                            f"{disp}: local SHA-256 mismatch for dist/{fname_str}: "
                            f"disk={actual_sha[:12]} != manifest={sha_val[:12]}"
                        )
        elif manifest_mode == "release-manifest":
            raw_url = (
                entry.get("release_url")
                or entry.get("download_url")
                or entry.get("url")
            )
            parsed_url = urlsplit(str(raw_url).strip()) if isinstance(raw_url, str) else None
            if (
                parsed_url is None
                or parsed_url.scheme != "https"
                or not parsed_url.netloc
                or not parsed_url.path
                or parsed_url.path == "/"
            ):
                errors.append(
                    f"{disp}: {eid} in mode='release-manifest' missing valid https:// Release URL: {raw_url!r}"
                )
            if local_pdf is not None and local_pdf.is_file():
                actual_bytes = local_pdf.stat().st_size
                if bytes_ok and actual_bytes != bytes_val:
                    errors.append(
                        f"{disp}: local cached PDF byte size mismatch for dist/{fname_str}: "
                        f"disk={actual_bytes} != manifest={bytes_val}"
                    )
                if sha_ok:
                    actual_sha = hashlib.sha256(local_pdf.read_bytes()).hexdigest()
                    if actual_sha != sha_val:
                        errors.append(
                            f"{disp}: local cached PDF SHA-256 mismatch for dist/{fname_str}: "
                            f"disk={actual_sha[:12]} != manifest={sha_val[:12]}"
                        )

    missing_vols = [v for v in active_vols if v not in covered_target_vols]
    if missing_vols:
        errors.append(
            f"{disp}: missing active {target_lang.upper()} volume entries: {missing_vols}"
        )
    if _is_v3_or_v4_active(manifest):
        min_pdf_vols = int(effective_quality_floors(manifest).get("min_pdf_volumes", len(active_vols)))
        if len(covered_target_vols) < min_pdf_vols:
            errors.append(
                f"{disp}: active {target_lang.upper()} volume count={len(covered_target_vols)} < min_pdf_volumes={min_pdf_vols}"
            )
    return len(volumes)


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
    volume: str = build_pdf.DEFAULT_PDF_VOLUME,
    expected_max_pages: int | None = None,
    expected_max_bytes: int | None = None,
    expected_min_ctm: float = 0.74,
    expected_min_bookmarks: int | None = None,
    allow_baseline_pdf_digest_drift: bool = False,
    pdf_manifest_path: Path | None = None,
) -> None:
    """Enforce PDF/UA structural tags, CTM scale, links, bookmarks, and input provenance."""
    if not pdf_path.is_file():
        disp = pdf_path.relative_to(ROOT).as_posix() if pdf_path.is_relative_to(ROOT) else str(pdf_path)
        errors.append(f"Missing compiled {label}: {disp}")
        return
    size = pdf_path.stat().st_size
    max_bytes = int(expected_max_bytes if expected_max_bytes is not None else manifest["pdf_max_bytes"])
    if size <= 0 or size >= max_bytes:
        errors.append(f"Invalid or oversized {label} ({size} bytes, limit {max_bytes}): {pdf_path.name}")

    try:
        reader = PdfReader(str(pdf_path))
    except Exception as exc:
        errors.append(f"Failed to open {label} with pypdf: {exc}")
        return

    if len(reader.pages) < expected_min_pages:
        errors.append(f"{label} page count too small: {len(reader.pages)} < {expected_min_pages}")
    if expected_max_pages is not None and len(reader.pages) > expected_max_pages:
        errors.append(f"{label} page count exceeds max_pages: {len(reader.pages)} > {expected_max_pages}")
    if not reader.outline:
        errors.append(f"{label} missing outline bookmarks")
    elif expected_min_bookmarks is not None:
        bm_count = _count_outline_bookmarks(reader.outline)
        if bm_count < expected_min_bookmarks:
            errors.append(f"{label} bookmark count too small: {bm_count} < {expected_min_bookmarks}")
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
        cover_uris: list[str] = []
        cover_annots = reader.pages[0].get("/Annots") or []
        if hasattr(cover_annots, "get_object"):
            cover_annots = cover_annots.get_object()
        for annot_ref in cover_annots:
            annot = annot_ref.get_object() if hasattr(annot_ref, "get_object") else annot_ref
            if not isinstance(annot, dict) or annot.get("/Subtype") != "/Link":
                continue
            action = annot.get("/A")
            if hasattr(action, "get_object"):
                action = action.get_object()
            if isinstance(action, dict) and action.get("/URI"):
                cover_uris.append(str(action.get("/URI")))
        expected_site_url = (
            "https://nanless.github.io/omni-language-model-tutorial/site_en/"
            if expected_lang.lower().startswith("en")
            else "https://nanless.github.io/omni-language-model-tutorial/site/"
        )
        if not any("github.com/nanless/omni-language-model-tutorial" in u for u in cover_uris):
            errors.append(f"{label} cover page 1 missing clickable GitHub repository link (github.com)")
        if not any(expected_site_url in u for u in cover_uris):
            errors.append(
                f"{label} cover page 1 missing clickable online course site link ({expected_site_url})"
            )
        if not any(u.endswith("THIRD_PARTY.md") for u in cover_uris):
            errors.append(f"{label} cover page 1 missing clickable THIRD_PARTY.md link")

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

    english = expected_lang.lower().startswith("en")
    end_marker = build_pdf.monograph_end_banner(manifest, english=english, volume=volume)
    try:
        page_stats = build_pdf.validate_pdf_pages(
            reader,
            end_marker=end_marker,
            min_pages=expected_min_pages,
            expected_font_size=expected_font_size,
            lang=expected_lang,
        )
        min_ctm = float(page_stats.get("min_ctm", 0.0))
        if min_ctm < expected_min_ctm:
            errors.append(
                f"{label} body shrunk by Chrome (min_CTM={min_ctm:.4f} < {expected_min_ctm:.2f})"
            )
    except (SystemExit, Exception) as exc:
        errors.append(f"{label} page/codepoint/TeX/CTM validation failed: {exc}")

    try:
        build_pdf.validate_pdf_links(pdf_path, reader=reader)
    except (SystemExit, Exception) as exc:
        errors.append(f"{label} link/bookmark validation failed: {exc}")

    rendered_outline: list[dict] | None = None
    skip_digest_drift = False
    if allow_baseline_pdf_digest_drift:
        mpath = pdf_manifest_path or (ROOT / "dist" / "PDF_MANIFEST.json")
        ok_manifest, reason = _verify_local_pdf_matches_release_manifest(pdf_path, mpath)
        if ok_manifest:
            skip_digest_drift = True
        else:
            errors.append(
                f"{label} --allow-baseline-pdf-digest-drift rejected ({reason})"
            )
    if not skip_digest_drift:
        try:
            def _capturing_html_builder(build_date: str) -> tuple[str, list[dict]]:
                nonlocal rendered_outline
                html_out, outline_out = html_builder(build_date)
                rendered_outline = outline_out
                return html_out, outline_out

            verify_pdf_input_metadata(reader, _capturing_html_builder, digest_fn)
        except (SystemExit, Exception) as exc:
            errors.append(f"{label} provenance metadata check failed: {exc}")

    try:
        build_pdf.validate_pdf_toc_page_numbers(reader, rendered_outline)
    except (SystemExit, Exception) as exc:
        errors.append(f"{label} TOC page-number validation failed: {exc}")

    try:
        build_pdf.validate_pdf_no_orphan_wraps(
            reader, english=expected_lang.lower().startswith("en")
        )
    except (SystemExit, Exception) as exc:
        errors.append(f"{label} narrow-column orphan-wrap validation failed: {exc}")


# ---------------------------------------------------------------------------
# ZH Publication Gate Checks
# ---------------------------------------------------------------------------


def check_chapters(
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
            f"Expected >= {floors['min_chapters']} authored chapters in scripts/book_manifest.json, "
            f"got {len(chapters)}"
        )
    if len(research) < floors["min_research_handbooks"]:
        errors.append(
            f"Expected >= {floors['min_research_handbooks']} authored research handbooks in scripts/book_manifest.json, "
            f"got {len(research)}"
        )

    expected_ch_files = {ch["file"] for ch in chapters}
    actual_ch_files = {p.name for p in (root / "chapters").glob("*.md")}
    if actual_ch_files != expected_ch_files:
        missing = sorted(expected_ch_files - actual_ch_files)
        extra = sorted(actual_ch_files - expected_ch_files)
        errors.append(
            f"chapters/*.md inventory differs from scripts/book_manifest.json "
            f"(actual={len(actual_ch_files)}, expected={len(expected_ch_files)}, "
            f"missing={missing[:5]}, extra={extra[:5]})"
        )

    v3_active = _is_v3_or_v4_active(manifest)
    capstones_zh_path = root / "exercises" / "capstones.md"
    if exercise_docs:
        exercises_dir = root / "exercises"
        expected_ex_files = {exercise_doc_path(doc, english=False, root=root).name for doc in exercise_docs}
        if v3_active and capstones_zh_path.is_file():
            expected_ex_files.add("capstones.md")
        actual_ex_files = (
            {p.name for p in exercises_dir.glob("*.md") if p.name != "README.md"}
            if exercises_dir.is_dir()
            else set()
        )
        if actual_ex_files != expected_ex_files:
            missing = sorted(expected_ex_files - actual_ex_files)
            extra = sorted(actual_ex_files - expected_ex_files)
            errors.append(
                f"exercises/*.md inventory differs from scripts/book_manifest.json "
                f"(actual={len(actual_ex_files)}, expected={len(expected_ex_files)}, "
                f"missing={missing[:5]}, extra={extra[:5]})"
            )
        if v3_active and "min_exercise_books" in floors:
            non_cap_books = [
                d for d in exercise_docs if exercise_doc_path(d, english=False, root=root).name != "capstones.md"
            ]
            if len(non_cap_books) < floors["min_exercise_books"]:
                errors.append(
                    f"Expected >= {floors['min_exercise_books']} authored v3 exercise workbooks, got {len(non_cap_books)}"
                )

    research_dir = root / "codes" / "chapters" / "ch00" / "research"
    expected_rs_files = {hb["file"] for hb in research}
    actual_rs_files = {p.name for p in research_dir.glob("*.md") if p.name != "README.md"} if research_dir.is_dir() else set()
    # Keep exact match with manifest (research handbooks are 01..08; README.md is index if present or absent)
    actual_all_rs = {p.name for p in research_dir.glob("*.md")} if research_dir.is_dir() else set()
    if (actual_all_rs - {"README.md"}) != (expected_rs_files - {"README.md"}) or not expected_rs_files.issubset(actual_all_rs):
        missing = sorted(expected_rs_files - actual_all_rs)
        extra = sorted((actual_all_rs - {"README.md"}) - expected_rs_files)
        errors.append(
            f"codes/chapters/ch00/research/*.md inventory differs from scripts/book_manifest.json "
            f"(actual={len(actual_all_rs)}, missing={missing[:5]}, extra={extra[:5]})"
        )

    deny_arxiv_re, retired_re = build_denylist_regexes(manifest)
    hb_anchors = collect_handbook_anchors(research_dir, manifest)
    ex_anchors = collect_exercise_anchors(manifest, english=False, root=root)
    eco_tabs = valid_ecosystem_tabs(manifest)
    paper_registry = load_paper_figures_registry(root=root)
    v3_active = _is_v3_or_v4_active(manifest)
    active_tag_re = equation_tag_regex(manifest) if v3_active else TAG_RE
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
    }

    def _merge_dl_stats(part: dict[str, int]) -> None:
        for k, v in part.items():
            dl_totals[k] = dl_totals.get(k, 0) + v

    total_tags = 0
    seen_exercises: set[str] = set()
    seen_prompt_exercises: set[str] = set()
    total_exercises = 0
    anchors_by_prefix: dict[str, list[int]] = {}
    referenced_fig_names: set[str] = set()
    manifest_fig_names = {Path(f["file"]).name for f in figs}

    def _record_exercise_anchors(anchors: list[str], display: str) -> None:
        nonlocal total_exercises
        if not exercise_docs:
            validate_chapter_exercise_anchors(anchors, display, errors)
        for ex_id in anchors:
            total_exercises += 1
            if ex_id in seen_exercises:
                errors.append(f"Duplicate exercise anchor {ex_id!r} in {display}")
            seen_exercises.add(ex_id)
            m = EXERCISE_ID_SPLIT_RE.fullmatch(ex_id)
            if not m:
                if exercise_docs:
                    errors.append(f"Malformed exercise anchor {ex_id!r} in {display}")
                continue
            anchors_by_prefix.setdefault(m.group(1), []).append(int(m.group(2)))

    def _record_prompt_anchors(prompt_anchors: list[str], display: str) -> None:
        for q_id in prompt_anchors:
            if q_id in seen_prompt_exercises:
                errors.append(f"Duplicate Layer-1 exercise prompt anchor {q_id!r} in {display}")
            seen_prompt_exercises.add(q_id)

    for ch in chapters:
        path = root / "chapters" / ch["file"]
        display = f"chapters/{ch['file']}"
        if not path.is_file():
            errors.append(f"Missing authored chapter: {display}")
            continue
        text = path.read_text(encoding="utf-8")

        numeric_tags = [(m.group(1), int(m.group(2)), m.group(3)) for m in active_tag_re.finditer(text)]
        validate_chapter_equation_tags(text, numeric_tags, display, errors, manifest=manifest)
        total_tags += len(numeric_tags)

        # Unique & monotonic <a id="eXX-YY"></a> exercise anchors (jointly across chapters/ + exercises/)
        ch_ex = EXERCISE_ANCHOR_RE.findall(text)
        _record_exercise_anchors(ch_ex, display)
        ch_prompt_ex = EXERCISE_PROMPT_ANCHOR_RE.findall(text)
        _record_prompt_anchors(ch_prompt_ex, display)

        referenced_fig_names.update(MD_ZH_FIG_RE.findall(text))
        masked_text = mask_fenced_code(text)
        validate_paper_figure_refs(masked_text, display, paper_registry, errors, root=root)
        for svg_ref in MD_ANY_FIG_SVG_RE.findall(masked_text):
            if MD_ZH_SVG_RE.fullmatch(svg_ref):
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
                    f"Non-allowlisted SVG figure path (must use ../figures/svg/*.svg or registered ../figures/papers/*.svg) "
                    f"in {display}: {svg_ref!r}"
                )
        check_markdown_hygiene(path, text, display, deny_arxiv_re, retired_re, errors)
        _merge_dl_stats(
            check_handbook_and_ecosystem_anchors(
                path,
                text,
                display,
                hb_anchors,
                dl_errors,
                valid_ecosystem_tabs=eco_tabs,
                ex_anchors=ex_anchors,
                require_exercise_fragment=bool(ch_prompt_ex) or v3_active,
            )
        )

    for ex_doc in exercise_docs:
        path = exercise_doc_path(ex_doc, english=False, root=root)
        display = path.relative_to(root).as_posix() if path.is_relative_to(root) else str(path)
        if not path.is_file():
            errors.append(f"Missing authored exercise book: {display}")
            continue
        text = path.read_text(encoding="utf-8")
        numeric_tags = [(m.group(1), int(m.group(2)), m.group(3)) for m in active_tag_re.finditer(text)]
        validate_chapter_equation_tags(text, numeric_tags, display, errors, manifest=manifest)
        total_tags += len(numeric_tags)
        _record_exercise_anchors(EXERCISE_ANCHOR_RE.findall(text), display)
        referenced_fig_names.update(MD_ZH_FIG_RE.findall(text))
        masked_text = mask_fenced_code(text)
        validate_paper_figure_refs(masked_text, display, paper_registry, errors, root=root)
        for svg_ref in MD_ANY_FIG_SVG_RE.findall(masked_text):
            if MD_ZH_SVG_RE.fullmatch(svg_ref):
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
                    f"Non-allowlisted SVG figure path (must use ../figures/svg/*.svg or registered ../figures/papers/*.svg) "
                    f"in {display}: {svg_ref!r}"
                )
        check_markdown_hygiene(path, text, display, deny_arxiv_re, retired_re, errors)
        _merge_dl_stats(
            check_handbook_and_ecosystem_anchors(
                path,
                text,
                display,
                hb_anchors,
                dl_errors,
                valid_ecosystem_tabs=eco_tabs,
                ex_anchors=ex_anchors,
                require_exercise_fragment=False,
            )
        )

    # Validate standalone exercises/capstones.md in v3 when not already listed in exercise_docs.
    if v3_active and capstones_zh_path.is_file():
        ex_doc_paths = {exercise_doc_path(d, english=False, root=root).resolve() for d in exercise_docs}
        cap_text = capstones_zh_path.read_text(encoding="utf-8")
        cap_anchors = CAPSTONE_ANCHOR_RE.findall(cap_text)
        min_caps = int(floors.get("min_capstones", 0))
        if min_caps and len(set(cap_anchors)) < min_caps:
            errors.append(
                f"Expected >= {min_caps} unique cap-XX anchors in exercises/capstones.md, got {len(set(cap_anchors))}"
            )
        if capstones_zh_path.resolve() not in ex_doc_paths:
            cap_display = "exercises/capstones.md"
            cap_tags = [(m.group(1), int(m.group(2)), m.group(3)) for m in active_tag_re.finditer(cap_text)]
            validate_chapter_equation_tags(cap_text, cap_tags, cap_display, errors, manifest=manifest)
            total_tags += len(cap_tags)
            referenced_fig_names.update(MD_ZH_FIG_RE.findall(cap_text))
            validate_paper_figure_refs(
                mask_fenced_code(cap_text), cap_display, paper_registry, errors, root=root
            )
            check_markdown_hygiene(capstones_zh_path, cap_text, cap_display, deny_arxiv_re, retired_re, errors)
            _merge_dl_stats(
                check_handbook_and_ecosystem_anchors(
                    capstones_zh_path,
                    cap_text,
                    cap_display,
                    hb_anchors,
                    dl_errors,
                    valid_ecosystem_tabs=eco_tabs,
                    ex_anchors=ex_anchors,
                    require_exercise_fragment=False,
                )
            )

    # Scan additional valid figure host dirs (e.g. docs/extensions/, ecosystem/) so relocated PNGs are never false orphans.
    for host_rel in valid_figure_host_dirs(manifest):
        if host_rel in {"chapters/", "exercises/"}:
            continue
        host_dir = root / host_rel.rstrip("/")
        if not host_dir.is_dir():
            continue
        for extra_md in sorted(host_dir.glob("*.md")):
            if extra_md.name.endswith("_EN.md"):
                continue
            extra_text = extra_md.read_text(encoding="utf-8")
            referenced_fig_names.update(MD_ZH_FIG_RE.findall(extra_text))
            extra_display = extra_md.relative_to(root).as_posix()
            validate_paper_figure_refs(
                mask_fenced_code(extra_text), extra_display, paper_registry, errors, root=root
            )

    if exercise_docs:
        for prefix, nums in sorted(anchors_by_prefix.items()):
            expected_nums = list(range(1, len(nums) + 1))
            if sorted(nums) != expected_nums:
                errors.append(
                    f"Non-monotonic exercise anchor numbering across chapters/+exercises/ for prefix e{prefix}-*: "
                    f"expected 1..{len(nums)}, got {sorted(nums)}"
                )

    unregistered_figs = sorted(referenced_fig_names - manifest_fig_names)
    orphaned_figs = sorted(manifest_fig_names - referenced_fig_names)
    if unregistered_figs or orphaned_figs:
        errors.append(
            f"Chapter figure coverage mismatch vs scripts/book_manifest.json "
            f"(unregistered={unregistered_figs[:5]}, orphaned={orphaned_figs[:5]})"
        )

    scope_label = "chapters/ + exercises/" if exercise_docs else "chapters/"
    if total_tags < floors["min_equations"]:
        errors.append(
            f"Expected >= {floors['min_equations']} total \\tag equations across {scope_label}, got {total_tags}"
        )
    if total_exercises < floors["min_exercises"] or len(seen_exercises) != total_exercises:
        errors.append(
            f"Expected >= {floors['min_exercises']} unique exercise anchors across {scope_label}, "
            f"got total={total_exercises}, unique={len(seen_exercises)}"
        )

    for hb in research:
        path = research_dir / hb["file"]
        display = f"codes/chapters/ch00/research/{hb['file']}"
        if not path.is_file():
            errors.append(f"Missing research handbook: {display}")
            continue
        text = path.read_text(encoding="utf-8")
        masked_hb = mask_fenced_code(text)
        validate_paper_figure_refs(masked_hb, display, paper_registry, errors, root=root)
        for svg_ref in HB_ANY_FIG_SVG_RE.findall(masked_hb):
            m_svg = HB_ZH_SVG_RE.fullmatch(svg_ref)
            if m_svg:
                svg_file = root / "figures" / "svg" / m_svg.group(1)
                if not svg_file.is_file():
                    errors.append(
                        f"Missing ZH handbook SVG asset on disk for {display}: figures/svg/{m_svg.group(1)}"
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
                    f"Non-allowlisted ZH handbook SVG path (must use ../../../../figures/svg/*.svg or registered figures/papers/*.svg) "
                    f"in {display}: {svg_ref!r}"
                )
        check_markdown_hygiene(path, text, display, deny_arxiv_re, retired_re, errors)
        _merge_dl_stats(
            check_handbook_and_ecosystem_anchors(
                path,
                text,
                display,
                hb_anchors,
                dl_errors,
                valid_ecosystem_tabs=eco_tabs,
                ex_anchors=ex_anchors,
                require_exercise_fragment=False,
            )
        )

    if deep_link_stats is not None:
        deep_link_stats.update(dl_totals)
    if strict_deep_links:
        errors.extend(dl_errors)

    return total_exercises, total_tags


def check_figures(manifest: dict, errors: list[str], *, root: Path = ROOT) -> None:
    floors = effective_quality_floors(manifest)
    figs = authored_figures(manifest)
    if len(figs) < floors["min_figures"]:
        errors.append(
            f"Expected >= {floors['min_figures']} authored figures in scripts/book_manifest.json, got {len(figs)}"
        )
    portable_figure_report_checks.check_portable_figure_reports(errors, root=root, check_en=False)


def check_labs(manifest: dict, errors: list[str], *, root: Path = ROOT) -> None:
    floors = effective_quality_floors(manifest)
    labs = authored_labs(manifest)
    sims = authored_micro_simulators(manifest)
    retired_redirects = retired_lab_redirects(manifest)
    if len(labs) < floors["min_browser_labs"]:
        errors.append(
            f"Expected >= {floors['min_browser_labs']} authored browser labs in scripts/book_manifest.json, got {len(labs)}"
        )
    if len(sims) < floors["min_micro_simulators"]:
        errors.append(
            f"Expected >= {floors['min_micro_simulators']} authored micro-simulators in scripts/book_manifest.json, got {len(sims)}"
        )
    lab_dir = root / "assets" / "readme" / "lab"
    expected_lab_names = {Path(lab["file"]).name for lab in labs}
    expected_sim_names = {Path(sim["file"]).name for sim in sims}

    # Separate retired 1-hop redirect shells from active browser tools (only when retired out of active lists).
    active_retired_lab_names = {
        name for name in retired_redirects if name.startswith("lab") and name not in expected_lab_names
    }
    active_retired_sim_names = {
        name for name in retired_redirects if name.startswith("sim") and name not in expected_sim_names
    }

    actual_lab_names = {p.name for p in lab_dir.glob("lab*.html")} - active_retired_lab_names
    if actual_lab_names != expected_lab_names:
        missing = sorted(expected_lab_names - actual_lab_names)
        extra = sorted(actual_lab_names - expected_lab_names)
        errors.append(
            f"assets/readme/lab/lab*.html inventory differs from scripts/book_manifest.json "
            f"(actual={len(actual_lab_names)}, missing={missing[:5]}, extra={extra[:5]})"
        )
    actual_sim_names = {p.name for p in lab_dir.glob("sim*.html")} - active_retired_sim_names
    if actual_sim_names != expected_sim_names:
        missing = sorted(expected_sim_names - actual_sim_names)
        extra = sorted(actual_sim_names - expected_sim_names)
        errors.append(
            f"assets/readme/lab/sim*.html inventory differs from scripts/book_manifest.json "
            f"(actual={len(actual_sim_names)}, missing={missing[:5]}, extra={extra[:5]})"
        )

    for shell_name in sorted(active_retired_lab_names | active_retired_sim_names):
        spec = retired_redirects.get(shell_name) or {}
        shell_path = lab_dir / shell_name
        if not shell_path.is_file():
            errors.append(f"Missing retired lab redirect shell: assets/readme/lab/{shell_name}")
            continue
        target_rel = str(spec.get("default_target_path") or "").strip()
        if target_rel and not (root / target_rel).is_file():
            errors.append(
                f"Retired lab redirect shell {shell_name} points to missing target: {target_rel}"
            )
        shell_text = shell_path.read_text(encoding="utf-8")
        if AUTOPLAY_ATTR_RE.search(shell_text):
            errors.append(
                f"Retired lab redirect shell must not enable autoplay: assets/readme/lab/{shell_name}"
            )
        for cdn in FORBIDDEN_CDN_SUBSTRINGS:
            if cdn in shell_text:
                errors.append(
                    f"Retired lab redirect shell contains forbidden CDN {cdn!r}: assets/readme/lab/{shell_name}"
                )

    for tool_kind, entries in (("browser lab", labs), ("micro-simulator", sims)):
        for entry in entries:
            path = root / entry["file"]
            if not path.is_file():
                errors.append(f"Missing authored {tool_kind}: {entry['file']}")
                continue
            text = path.read_text(encoding="utf-8")
            if AUTOPLAY_ATTR_RE.search(text):
                errors.append(f"Authored {tool_kind} must not enable audio/video autoplay attribute: {entry['file']}")
            for cdn in FORBIDDEN_CDN_SUBSTRINGS:
                if cdn in text:
                    errors.append(
                        f"Authored {tool_kind} contains forbidden external CDN reference {cdn!r}: {entry['file']}"
                    )
            inspector = SiteDomInspector()
            inspector.feed(text)
            inspector.close()
            if inspector.autoplay_elements:
                errors.append(
                    f"Authored {tool_kind} has autoplay attribute on {inspector.autoplay_elements}: {entry['file']}"
                )
            if inspector.external_asset_urls:
                errors.append(
                    f"Authored {tool_kind} loads external asset URLs {inspector.external_asset_urls[:3]}: {entry['file']}"
                )


def check_lockfile(manifest: dict, errors: list[str], *, root: Path = ROOT) -> int:
    floors = effective_quality_floors(manifest)
    min_pinned = floors["min_lockfile_pinned"]
    lock_path = root / "codes" / "chapters" / "ch00" / "SOURCES.lock.json"
    fetcher_path = root / "codes" / "chapters" / "ch00" / "upstream" / "fetch_upstreams.py"
    if not fetcher_path.is_file():
        errors.append("Missing codes/chapters/ch00/upstream/fetch_upstreams.py")
    if not lock_path.is_file():
        errors.append("Missing codes/chapters/ch00/SOURCES.lock.json")
        return 0

    data = strict_json_loads(lock_path.read_bytes())
    repos = data.get("repositories", [])
    if not isinstance(repos, list):
        errors.append("SOURCES.lock.json 'repositories' must be a JSON list")
        return 0

    declared_total = data.get("total_repositories")
    if declared_total is not None and declared_total != len(repos):
        errors.append(
            f"SOURCES.lock.json total_repositories={declared_total} != len(repositories)={len(repos)}"
        )

    seen_ids: set[str] = set()
    seen_urls: set[str] = set()
    pinned_valid = 0
    unverified_ids: list[str] = []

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

        status = entry.get("fetch_status")
        if status == "unverified_upstream":
            unverified_ids.append(rid)
        elif status == "pinned":
            sha = entry.get("commit_sha")
            if isinstance(sha, str) and FULL_GIT_SHA_RE.fullmatch(sha):
                pinned_valid += 1
            else:
                errors.append(
                    f"SOURCES.lock.json pinned entry {rid} has invalid 40-lowercase-hex commit_sha: {sha!r}"
                )

    if unverified_ids:
        errors.append(
            f"SOURCES.lock.json contains unverified_upstream entries (must be 0): {unverified_ids[:10]}"
        )
    if pinned_valid != len(repos) or pinned_valid < min_pinned:
        errors.append(
            f"SOURCES.lock.json expected 100% pinned entries >= {min_pinned} with valid "
            f"40-char SHA, got pinned={pinned_valid}/total={len(repos)}"
        )
    return len(repos)


def check_site(manifest: dict, errors: list[str], *, root: Path = ROOT) -> None:
    expected_digest = build_site.site_source_digest(manifest)
    floors = effective_quality_floors(manifest)
    verify_site_contract(
        root / "site",
        manifest,
        expected_digest,
        errors,
        chapters_md_dir=root / "chapters",
        peer_site_dir=root / "site_en",
        expected_min_eq_anchors=floors["min_equations"],
        check_audio_wav_inventory=True,
        root=root,
    )


def check_pdf(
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
            expected_lang="zh-CN",
            expected_font_size=16.0,
            expected_min_pages=int(gates["min_pages"]),
            expected_min_formulas=int(gates["min_formulas"]),
            expected_min_lbody=int(gates.get("min_lbody", EXPECTED_PDF_MIN_LBODY)),
            expected_max_pages=int(gates["max_pages"]) if "max_pages" in gates else None,
            expected_max_bytes=int(gates["max_bytes"]) if "max_bytes" in gates else None,
            expected_min_ctm=float(gates.get("min_ctm", 0.74)),
            expected_min_bookmarks=int(gates["min_bookmarks"]) if "min_bookmarks" in gates else None,
            allow_baseline_pdf_digest_drift=allow_baseline_pdf_digest_drift,
            pdf_manifest_path=Path(root) / "dist" / "PDF_MANIFEST.json",
            html_builder=lambda d, v=volume: build_pdf.build_combined_html(d, manifest, volume=v),
            digest_fn=lambda v=volume: build_pdf.pdf_source_digest(manifest, volume=v),
            label=f"ZH PDF ({volume})",
            volume=volume,
        )
        return

    resolved_mode = resolve_pdf_mode(manifest, pdf_mode)
    if resolved_mode == "release-manifest":
        verify_pdf_release_manifest(manifest, errors, english=False, root=root)
        return

    dist_dir = Path(root) / "dist"
    active_vols = active_pdf_volume_keys(manifest)
    for vol in active_vols:
        vol_pdf = dist_dir / volume_pdf_filename_for_check(manifest, vol, english=False)
        gates = pdf_volume_gates(manifest, vol)
        vol_slug = volume_slug_for_label(manifest, vol)
        verify_pdf_contract(
            vol_pdf,
            manifest,
            errors,
            expected_lang="zh-CN",
            expected_font_size=16.0,
            expected_min_pages=int(gates["min_pages"]),
            expected_min_formulas=int(gates["min_formulas"]),
            expected_min_lbody=int(gates.get("min_lbody", EXPECTED_PDF_MIN_LBODY)),
            expected_max_pages=int(gates["max_pages"]) if "max_pages" in gates else None,
            expected_max_bytes=int(gates["max_bytes"]) if "max_bytes" in gates else None,
            expected_min_ctm=float(gates.get("min_ctm", 0.74)),
            expected_min_bookmarks=int(gates["min_bookmarks"]) if "min_bookmarks" in gates else None,
            allow_baseline_pdf_digest_drift=allow_baseline_pdf_digest_drift,
            pdf_manifest_path=dist_dir / "PDF_MANIFEST.json",
            html_builder=lambda d, v=vol: build_pdf.build_combined_html(d, manifest, volume=v),
            digest_fn=lambda v=vol: build_pdf.pdf_source_digest(manifest, volume=v),
            label=f"ZH PDF ({vol_slug})",
            volume=vol,
        )

    if "vol1_core" in active_vols and manifest.get("pdf_filename_zh"):
        alias_pdf = dist_dir / manifest["pdf_filename_zh"]
        vol1_pdf = dist_dir / volume_pdf_filename_for_check(manifest, "vol1_core", english=False)
        verify_pdf_alias_sha256(alias_pdf, vol1_pdf, errors, label="ZH PDF")


def main(argv: list[str] | None = None) -> int:
    from scripts.manifest_utils import validate_chapter_code_pkg

    parser = argparse.ArgumentParser(
        description="Publication quality gate for omni-language-model-tutorial (Chinese edition)."
    )
    parser.add_argument(
        "--strict-deep-links",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Fail on bare or invalid #sec-*/#ws-* handbook links and ecosystem.html #tab-* links (default: enabled; pass --no-strict-deep-links to audit only).",
    )
    parser.add_argument(
        "--chapters-only",
        action="store_true",
        help="Run only chapter/exercise/handbook & code-pkg checks (skip figures/labs/lockfile/site/PDF).",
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
    for ch in authored_chapters(manifest):
        try:
            validate_chapter_code_pkg(ch, root=ROOT)
        except ValueError as exc:
            errors.append(str(exc))
    deep_link_stats: dict[str, int] = {}
    total_exercises, total_tags = check_chapters(
        manifest,
        errors,
        strict_deep_links=args.strict_deep_links,
        deep_link_stats=deep_link_stats,
    )
    lockfile_total = 0
    resolved_pdf_mode = resolve_pdf_mode(manifest, args.pdf_mode)
    if not args.chapters_only:
        check_figures(manifest, errors)
        check_labs(manifest, errors)
        lockfile_total = check_lockfile(manifest, errors)
        check_site(manifest, errors)
        check_pdf(
            manifest,
            errors,
            pdf_mode=args.pdf_mode,
            allow_baseline_pdf_digest_drift=args.allow_baseline_pdf_digest_drift,
        )

    dl_mode = "STRICT" if args.strict_deep_links else "AUDIT"
    print(
        f"[deep-links:{dl_mode}] HB(valid={deep_link_stats.get('hb_valid', 0)}, "
        f"bare={deep_link_stats.get('hb_bare', 0)}, invalid={deep_link_stats.get('hb_invalid', 0)}) | "
        f"ecosystem(valid={deep_link_stats.get('eco_valid', 0)}, "
        f"bare={deep_link_stats.get('eco_bare', 0)}, invalid={deep_link_stats.get('eco_invalid', 0)}) | "
        f"exercises(valid={deep_link_stats.get('ex_valid', 0)}, "
        f"bare={deep_link_stats.get('ex_bare', 0)}, invalid={deep_link_stats.get('ex_invalid', 0)})"
    )

    if errors:
        print(f"=== QUALITY CHECK FAILED ({len(errors)} issue(s)) ===", file=sys.stderr)
        for err in errors:
            print(f"  [FAIL] {err}", file=sys.stderr)
        return 1

    if args.chapters_only:
        print(
            f"QUALITY CHECK PASSED (--chapters-only): {len(authored_chapters(manifest))} authored chapters, "
            f"{len(authored_research(manifest))} research handbooks, "
            f"{total_exercises} exercises, {total_tags} equation tags verified."
        )
        return 0

    wav_count = len(list((ROOT / "codes" / "chapters").glob("ch*/audio/*.wav")))
    site_audio_total, _ = _count_site_audio_tags(ROOT / "site")
    vol_count = len(active_pdf_volume_keys(manifest))
    pdf_summary = (
        f"dist/PDF_MANIFEST.json ({resolved_pdf_mode})"
        if resolved_pdf_mode == "release-manifest"
        else f"{vol_count}-volume ZH PDFs ({resolved_pdf_mode})"
    )
    print(
        f"QUALITY CHECK PASSED: {len(authored_chapters(manifest))} authored chapters, "
        f"{len(authored_research(manifest))} research handbooks, "
        f"{len(authored_figures(manifest))} ZH figures & {len(portable_figure_report_checks.QUANT_CONTRACTS)} reports, "
        f"{len(authored_labs(manifest))} labs + {len(authored_micro_simulators(manifest))} sims, "
        f"{wav_count} WAVs ({site_audio_total} site players), "
        f"{total_exercises} exercises, {total_tags} equation tags, "
        f"{lockfile_total} lockfile repos, site/ & {pdf_summary} verified."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
