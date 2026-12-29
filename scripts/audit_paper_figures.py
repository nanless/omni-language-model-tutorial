#!/usr/bin/env python3
"""Read-only automated compliance & print-quality gate for third-party paper figures (N-04).

Pure Python stdlib + Pillow (``PIL``).

Checks enforced on ``figures/papers/MANIFEST.json``:
  0. Wave 0 scaffold handling: if ``figures/papers/MANIFEST.json`` is absent or
     ``figures`` is empty (and no unregistered image files exist in
     ``figures/papers/``), prints ``[OK] 0 registered paper figures (Wave 0 scaffold)``
     and exits 0.
  1. 12 required metadata fields per entry:
     ``id, file, tier, format, source_type, license, attribution, url,
       chapter_id, width, height, sha256``.
  2. Physical file integrity inside ``figures/papers/``:
     exists, regular non-symlink file, ``st_nlink == 1``, exact SHA-256 match,
     and 1:1 coverage with no unregistered orphan image files.
  3. License redlines & explicit whitelists (aligned with R14-01):
     - Strictly forbids ``Non-OSI``, ``CC BY-NC-ND``, ``SPDX=NONE``,
       ``NOASSERTION``, ``missing-LICENSE`` (and ``ND`` / ``All Rights Reserved``).
     - Whitelists ``LICENSE-MIT`` (e.g. ``NVIDIA/personaplex``) and
       ``README.md#License`` specifically for ``MoonshotAI/Kimi-Audio``.
     - ``⚠️SA`` (ShareAlike) entries MUST declare ``unmodified: true``.
     - ``🔒NC`` (NonCommercial) entries MUST declare ``nc_isolated: true``.
  4. Tier-1 print hard gates for raster PNG/JPG via ``PIL.Image``:
     - Measured ``width`` and ``height`` match manifest metadata;
     - ``width >= 900``;
     - ``0.55 <= width / height <= 2.60`` (strict ``AR <= 2.60``);
     - ``file_bytes <= 460800`` (``450 KiB``);
     - Non-``⚠️SA`` entries MUST NOT contain an alpha / transparency channel
       (prevents dark-mode black-box artifacts).
  5. Native SVG security gate (``format == "svg"``, e.g. ``PF-70`` / ``PF-107``):
     - Well-formed XML with ``<svg>`` root and valid positive ``viewBox``;
     - Zero ``<script``, zero inline ``on*=`` handlers, zero ``javascript:`` URIs;
     - Zero external ``http://`` / ``https://`` resource loads (standard XML
       namespace URIs in ``xmlns*`` attributes are permitted).
  6. Tier-2 PDF exclusion guard:
     - Scans ``chapters/*.md`` and ``chapters_en/*.md`` (ignoring fenced code
       blocks) to ensure no ``tier == 2`` figure is embedded as a PDF print image.

Usage:
  python scripts/audit_paper_figures.py
  python scripts/audit_paper_figures.py --check
  python scripts/audit_paper_figures.py --strict
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import sys
from typing import Any
import xml.etree.ElementTree as ET

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
PAPERS_DIR_REL = Path("figures/papers")
MANIFEST_REL = PAPERS_DIR_REL / "MANIFEST.json"

REQUIRED_FIELDS: tuple[str, ...] = (
    "id",
    "file",
    "tier",
    "format",
    "source_type",
    "license",
    "attribution",
    "url",
    "chapter_id",
    "width",
    "height",
    "sha256",
)

ALLOWED_FORMATS = frozenset({"png", "jpg", "jpeg", "svg"})
RASTER_FORMATS = frozenset({"png", "jpg", "jpeg"})
IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".svg", ".webp", ".gif"})
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

# Tier-1 print hard bounds (aligned with R11-08 & R14-01)
TIER1_MIN_WIDTH = 900
TIER1_MIN_AR = 0.55
TIER1_MAX_AR = 2.60
TIER1_MAX_BYTES = 460_800  # 450 KiB

# License redlines
FORBIDDEN_LICENSE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("Non-OSI", re.compile(r"\bNon[\s_-]*OSI\b", re.IGNORECASE)),
    ("CC BY-NC-ND", re.compile(r"\bCC[\s_-]*BY[\s_-]*NC[\s_-]*ND\b", re.IGNORECASE)),
    ("CC BY-ND", re.compile(r"\bCC[\s_-]*BY[\s_-]*ND\b", re.IGNORECASE)),
    ("SPDX=NONE", re.compile(r"\bSPDX\s*=\s*NONE\b", re.IGNORECASE)),
    ("NOASSERTION", re.compile(r"\bNOASSERTION\b", re.IGNORECASE)),
    ("missing-LICENSE", re.compile(r"\bmissing[\s_-]*LICENSE\b", re.IGNORECASE)),
    ("All Rights Reserved", re.compile(r"\bAll\s+Rights\s+Reserved\b", re.IGNORECASE)),
)
BARE_NONE_RE = re.compile(r"^\s*(?:NONE|UNKNOWN|UNLICENSED|N/?A)\s*$", re.IGNORECASE)

# ShareAlike & NonCommercial detection
SA_LICENSE_RE = re.compile(
    r"(?:⚠️\s*SA|\bCC[\s_-]*BY(?:[\s_-]*NC)?[\s_-]*SA\b|\bShareAlike\b|\bBY-SA\b)",
    re.IGNORECASE,
)
NC_LICENSE_RE = re.compile(
    r"(?:🔒\s*NC|\bCC[\s_-]*BY[\s_-]*NC(?:[\s_-]*SA)?\b|\bNon[\s_-]*Commercial\b|\bOneWay\s+Noncommercial\b|\bBY-NC\b)",
    re.IGNORECASE,
)

# License source whitelists (aligned with R14-01 H-05)
STANDARD_LICENSE_FILES = frozenset(
    {
        "LICENSE",
        "LICENSE.txt",
        "LICENSE.md",
        "COPYING",
        "LICENSE-MIT",  # NVIDIA/personaplex
        "LICENSE-APACHE",
        "LICENSE.APACHE",
        "LICENSE.MIT",
    }
)
README_LICENSE_WHITELIST_REPOS = frozenset(
    {
        "moonshotai/kimi-audio",
    }
)

# SVG security checks
SVG_SCRIPT_RE = re.compile(r"<\s*script\b", re.IGNORECASE)
SVG_EVENT_HANDLER_RE = re.compile(r"\bon[a-z]+\s*=", re.IGNORECASE)
SVG_JS_URI_RE = re.compile(r"javascript\s*:", re.IGNORECASE)
SVG_EXTERNAL_URL_RE = re.compile(r"https?://[^\s\"'<>)]+", re.IGNORECASE)

ALLOWED_SVG_XMLNS_PREFIXES = (
    "http://www.w3.org/",
    "https://www.w3.org/",
    "http://purl.org/dc/",
    "http://creativecommons.org/ns",
    "https://creativecommons.org/ns",
    "http://sodipodi.sourceforge.net/",
    "http://www.inkscape.org/",
    "http://ns.adobe.com/",
)

# Markdown image, link & HTML <img>/<a> extraction (skipping fenced code blocks)
FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")
MD_IMAGE_RE = re.compile(r"!\[[^\]]*\]\(\s*(?P<target>[^)\s]+)(?:\s+[\"'][^\"']*[\"'])?\s*\)")
MD_LINK_RE = re.compile(r"(?<!!)\[[^\]]*\]\(\s*(?P<target>[^)\s]+)(?:\s+[\"'][^\"']*[\"'])?\s*\)")
HTML_IMG_SRC_RE = re.compile(
    r"<\s*img\b[^>]*\bsrc\s*=\s*(?:\"([^\"]+)\"|'([^']+)'|([^\s>]+))",
    re.IGNORECASE,
)
HTML_A_HREF_RE = re.compile(
    r"<\s*a\b[^>]*\bhref\s*=\s*(?:\"([^\"]+)\"|'([^']+)'|([^\s>]+))",
    re.IGNORECASE,
)


def _is_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_pos_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val) and val > 0


def _parse_tier(raw: Any) -> int | None:
    if _is_int(raw) and raw in (1, 2):
        return int(raw)
    if isinstance(raw, str):
        s = raw.strip().lower()
        if s in {"1", "tier1", "tier-1"}:
            return 1
        if s in {"2", "tier2", "tier-2"}:
            return 2
    return None


def _is_sa_entry(entry: dict[str, Any]) -> bool:
    haystack = " ".join(
        str(entry.get(k, ""))
        for k in ("license", "license_badge", "spdx", "license_tag")
        if entry.get(k) is not None
    )
    flags = entry.get("flags")
    if isinstance(flags, list):
        haystack += " " + " ".join(str(x) for x in flags)
    return bool(SA_LICENSE_RE.search(haystack))


def _is_nc_entry(entry: dict[str, Any]) -> bool:
    haystack = " ".join(
        str(entry.get(k, ""))
        for k in ("license", "license_badge", "spdx", "license_tag")
        if entry.get(k) is not None
    )
    flags = entry.get("flags")
    if isinstance(flags, list):
        haystack += " " + " ".join(str(x) for x in flags)
    return bool(NC_LICENSE_RE.search(haystack))


def _is_kimi_audio_entry(entry: dict[str, Any]) -> bool:
    haystack = " ".join(
        str(entry.get(k, ""))
        for k in ("repo", "source_repo", "url", "attribution", "id")
        if entry.get(k) is not None
    ).lower()
    return any(repo in haystack for repo in README_LICENSE_WHITELIST_REPOS)


def _check_license_compliance(entry: dict[str, Any], fig_id: str, errors: list[str]) -> None:
    lic = str(entry.get("license", "")).strip()
    spdx = str(entry.get("spdx", "")).strip() if entry.get("spdx") is not None else ""
    lic_source = (
        str(entry.get("license_source") or entry.get("license_file") or "").strip()
    )

    for field_name, field_val in (("license", lic), ("spdx", spdx), ("license_source", lic_source)):
        if not field_val:
            continue
        if BARE_NONE_RE.match(field_val):
            errors.append(
                f"[license] {fig_id}: forbidden {field_name}={field_val!r} (bare NONE/UNKNOWN)."
            )
        for label, pat in FORBIDDEN_LICENSE_PATTERNS:
            if pat.search(field_val):
                errors.append(
                    f"[license] {fig_id}: forbidden license marker {label!r} in {field_name}={field_val!r}."
                )

    # Validate optional license_source / license_file against standard files + R14-01 whitelist
    if lic_source:
        src_basename = lic_source.split("/")[-1]
        if lic_source in STANDARD_LICENSE_FILES or src_basename in STANDARD_LICENSE_FILES:
            pass  # Standard LICENSE / LICENSE-MIT (e.g. NVIDIA/personaplex)
        elif lic_source.lower() == "readme.md#license" or lic_source.lower().endswith("/readme.md#license"):
            if not _is_kimi_audio_entry(entry):
                errors.append(
                    f"[license] {fig_id}: license_source={lic_source!r} is only whitelisted "
                    f"for {sorted(README_LICENSE_WHITELIST_REPOS)}."
                )
        elif lic_source.lower().startswith(("http://", "https://", "arxiv")):
            pass  # Explicit upstream license URL or arXiv license declaration
        else:
            errors.append(
                f"[license] {fig_id}: unrecognized license_source={lic_source!r} "
                f"(expected standard LICENSE / LICENSE-MIT / whitelisted README.md#License)."
            )

    if _is_sa_entry(entry) and entry.get("unmodified") is not True:
        errors.append(
            f"[license] {fig_id}: ShareAlike (⚠️SA) entry must set 'unmodified': true."
        )

    if _is_nc_entry(entry) and entry.get("nc_isolated") is not True:
        errors.append(
            f"[license] {fig_id}: NonCommercial (🔒NC) entry must set 'nc_isolated': true."
        )


def _has_alpha_channel(img: Image.Image) -> bool:
    """Return True if a PIL Image carries an alpha or tRNS transparency channel."""
    if "A" in img.mode or "a" in img.mode:
        return True
    if img.info.get("transparency") is not None:
        return True
    return False


def _resolve_paper_file(papers_dir: Path, raw_file: str) -> Path | None:
    """Resolve `file` inside `figures/papers/` safely (blocks path traversal)."""
    rel = Path(raw_file)
    if rel.is_absolute():
        return None
    parts = rel.parts
    if parts[:2] == ("figures", "papers"):
        rel = Path(*parts[2:])
    candidate = papers_dir / rel
    try:
        resolved_dir = papers_dir.resolve()
        resolved_cand = candidate.resolve(strict=False)
        resolved_cand.relative_to(resolved_dir)
    except ValueError:
        return None
    return candidate


def _check_svg_security(
    path: Path,
    fig_id: str,
    tier: int,
    declared_w: float,
    declared_h: float,
    file_bytes: int,
    errors: list[str],
) -> None:
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        errors.append(f"[svg] {fig_id}: failed to read UTF-8 SVG: {exc}")
        return

    if SVG_SCRIPT_RE.search(text):
        errors.append(f"[svg] {fig_id}: forbidden <script> element found in SVG.")
    if SVG_EVENT_HANDLER_RE.search(text):
        errors.append(f"[svg] {fig_id}: forbidden inline event handler (on*=) found in SVG.")
    if SVG_JS_URI_RE.search(text):
        errors.append(f"[svg] {fig_id}: forbidden javascript: URI found in SVG.")

    try:
        root_el = ET.fromstring(text)
    except ET.ParseError as exc:
        errors.append(f"[svg] {fig_id}: malformed XML in SVG: {exc}")
        return

    tag_local = root_el.tag.split("}")[-1].lower()
    if tag_local != "svg":
        errors.append(f"[svg] {fig_id}: root element is <{tag_local}>, expected <svg>.")

    vb_raw = root_el.attrib.get("viewBox") or root_el.attrib.get("viewbox")
    if not vb_raw:
        errors.append(f"[svg] {fig_id}: missing required viewBox attribute on <svg>.")
    else:
        tokens = re.split(r"[\s,]+", vb_raw.strip())
        if len(tokens) != 4:
            errors.append(f"[svg] {fig_id}: invalid viewBox={vb_raw!r} (expected 4 numbers).")
        else:
            try:
                _, _, vw, vh = (float(t) for t in tokens)
            except ValueError:
                errors.append(f"[svg] {fig_id}: non-numeric viewBox={vb_raw!r}.")
            else:
                if not (math.isfinite(vw) and math.isfinite(vh) and vw > 0 and vh > 0):
                    errors.append(f"[svg] {fig_id}: viewBox width/height must be positive ({vb_raw!r}).")
                else:
                    if abs(vw - declared_w) > 1.0 or abs(vh - declared_h) > 1.0:
                        errors.append(
                            f"[svg] {fig_id}: viewBox ({vw:g}x{vh:g}) does not match "
                            f"manifest ({declared_w:g}x{declared_h:g})."
                        )
                    if tier == 1:
                        ar = vw / vh
                        if not (TIER1_MIN_AR <= ar <= TIER1_MAX_AR):
                            errors.append(
                                f"[svg] {fig_id}: Tier-1 SVG aspect ratio {ar:.3f} outside "
                                f"[{TIER1_MIN_AR}, {TIER1_MAX_AR}]."
                            )
                        if file_bytes > TIER1_MAX_BYTES:
                            errors.append(
                                f"[svg] {fig_id}: Tier-1 SVG size {file_bytes} B exceeds "
                                f"{TIER1_MAX_BYTES} B (450 KiB)."
                            )

    # Check every XML element attribute & text for non-namespace external http(s):// loads
    # First inspect attribute values directly on parsed tree
    for el in root_el.iter():
        for attr_name, attr_val in el.attrib.items():
            if not attr_val:
                continue
            local_attr = attr_name.split("}")[-1].lower()
            for url in SVG_EXTERNAL_URL_RE.findall(attr_val):
                # Allow standard XML namespace URIs only inside xmlns* attributes
                if local_attr == "xmlns" or attr_name.startswith("xmlns"):
                    if any(url.startswith(pref) for pref in ALLOWED_SVG_XMLNS_PREFIXES):
                        continue
                errors.append(
                    f"[svg] {fig_id}: external resource URL {url!r} forbidden in attribute {attr_name!r}."
                )
        if el.text and SVG_EXTERNAL_URL_RE.search(el.text):
            # Reject CSS @import / url(http...) inside <style> or any element text
            for url in SVG_EXTERNAL_URL_RE.findall(el.text):
                if any(url.startswith(pref) for pref in ALLOWED_SVG_XMLNS_PREFIXES):
                    continue
                errors.append(
                    f"[svg] {fig_id}: external resource URL {url!r} forbidden in SVG text content."
                )

    # Also scan raw text outside xmlns="..." declarations to catch DTD/PI external loads
    stripped_xmlns = re.sub(
        r'\bxmlns(?::[A-Za-z0-9_.-]+)?\s*=\s*(?:"[^"]*"|\'[^\']*\')',
        "",
        text,
    )
    for url in SVG_EXTERNAL_URL_RE.findall(stripped_xmlns):
        if any(url.startswith(pref) for pref in ALLOWED_SVG_XMLNS_PREFIXES):
            continue
        msg = f"[svg] {fig_id}: external URL {url!r} detected in raw SVG source."
        if msg not in errors:
            errors.append(msg)


def _check_tier2_pdf_exclusion(
    root: Path,
    tier2_files: dict[str, str],
    errors: list[str],
) -> int:
    """Scan chapters/*.md and chapters_en/*.md to ensure no Tier-2 figure is embedded."""
    if not tier2_files:
        return 0

    files_scanned = 0
    for ch_dir_name in ("chapters", "chapters_en"):
        ch_dir = root / ch_dir_name
        if not ch_dir.is_dir():
            continue
        for md_path in sorted(ch_dir.glob("*.md")):
            files_scanned += 1
            rel = md_path.relative_to(root).as_posix()
            try:
                lines = md_path.read_text(encoding="utf-8").splitlines()
            except OSError as exc:
                errors.append(f"[tier2-guard] Failed to read {rel}: {exc}")
                continue

            in_fence = False
            fence_char = ""
            fence_len = 0

            for lineno, line in enumerate(lines, start=1):
                fm = FENCE_RE.match(line)
                if fm:
                    marker = fm.group(1)
                    if not in_fence:
                        in_fence = True
                        fence_char = marker[0]
                        fence_len = len(marker)
                    elif marker[0] == fence_char and len(marker) >= fence_len:
                        in_fence = False
                    continue
                if in_fence:
                    continue

                targets: list[str] = []
                for m in MD_IMAGE_RE.finditer(line):
                    targets.append(m.group("target"))
                for m in HTML_IMG_SRC_RE.finditer(line):
                    src = m.group(1) or m.group(2) or m.group(3) or ""
                    if src:
                        targets.append(src)

                for raw_target in targets:
                    clean_target = raw_target.split("#", 1)[0].split("?", 1)[0]
                    basename = Path(clean_target).name
                    if basename in tier2_files:
                        errors.append(
                            f"[tier2-guard] {rel}:{lineno}: Tier-2 figure {tier2_files[basename]} "
                            f"({basename}) must not be embedded as a PDF print image ({raw_target!r})."
                        )
    return files_scanned


def _check_positive_chapter_coverage(
    root: Path,
    tier1_files: dict[str, str],
    tier2_files: dict[str, str],
    errors: list[str],
) -> dict[str, int]:
    """In --strict mode, require every Tier-1 figure to be embedded and every Tier-2
    figure to be linked/referenced in both chapters/*.md and chapters_en/*.md (0 orphans).

    Skips gracefully on minimal synthetic figure-only test roots without chapters dirs.
    """
    is_main_repo = root.resolve() == ROOT.resolve()
    zh_dir = root / "chapters"
    en_dir = root / "chapters_en"
    check_dirs: list[tuple[str, Path]] = []
    if is_main_repo or zh_dir.is_dir():
        check_dirs.append(("chapters", zh_dir))
    if is_main_repo or en_dir.is_dir():
        check_dirs.append(("chapters_en", en_dir))
    if not check_dirs:
        return {"coverage_dirs_checked": 0, "tier1_orphans": 0, "tier2_orphans": 0}

    tier1_orphans = 0
    tier2_orphans = 0
    for label, ch_dir in check_dirs:
        embedded: set[str] = set()
        linked: set[str] = set()
        if not ch_dir.is_dir():
            errors.append(f"[coverage] Missing required directory for --strict check: {label}/")
            continue
        for md_path in sorted(ch_dir.glob("*.md")):
            try:
                lines = md_path.read_text(encoding="utf-8").splitlines()
            except OSError as exc:
                errors.append(f"[coverage] Failed to read {label}/{md_path.name}: {exc}")
                continue
            in_fence = False
            fence_char = ""
            fence_len = 0
            for line in lines:
                fm = FENCE_RE.match(line)
                if fm:
                    marker = fm.group(1)
                    if not in_fence:
                        in_fence = True
                        fence_char = marker[0]
                        fence_len = len(marker)
                    elif marker[0] == fence_char and len(marker) >= fence_len:
                        in_fence = False
                    continue
                if in_fence:
                    continue
                for m in MD_IMAGE_RE.finditer(line):
                    tgt = m.group("target").split("#", 1)[0].split("?", 1)[0]
                    if "figures/papers/" in tgt:
                        embedded.add(Path(tgt).name)
                for m in HTML_IMG_SRC_RE.finditer(line):
                    src = (m.group(1) or m.group(2) or m.group(3) or "").split("#", 1)[0].split("?", 1)[0]
                    if "figures/papers/" in src:
                        embedded.add(Path(src).name)
                for m in MD_LINK_RE.finditer(line):
                    tgt = m.group("target").split("#", 1)[0].split("?", 1)[0]
                    if "figures/papers/" in tgt:
                        linked.add(Path(tgt).name)
                for m in HTML_A_HREF_RE.finditer(line):
                    href = (m.group(1) or m.group(2) or m.group(3) or "").split("#", 1)[0].split("?", 1)[0]
                    if "figures/papers/" in href:
                        linked.add(Path(href).name)

        for basename, fig_id in sorted(tier1_files.items(), key=lambda kv: kv[1]):
            if basename not in embedded:
                tier1_orphans += 1
                errors.append(
                    f"[coverage] {fig_id} ({basename}): Tier-1 paper figure is not embedded "
                    f"as a Markdown image in {label}/*.md (0 orphans allowed in --strict)."
                )
        for basename, fig_id in sorted(tier2_files.items(), key=lambda kv: kv[1]):
            if basename not in linked:
                tier2_orphans += 1
                errors.append(
                    f"[coverage] {fig_id} ({basename}): Tier-2 paper figure is not linked/referenced "
                    f"in {label}/*.md (0 orphans allowed in --strict)."
                )

    return {
        "coverage_dirs_checked": len(check_dirs),
        "tier1_orphans": tier1_orphans,
        "tier2_orphans": tier2_orphans,
    }


def run_audit(
    root: Path = ROOT,
    *,
    manifest_path: Path | None = None,
    strict: bool = False,
) -> tuple[list[str], dict[str, Any]]:
    errors: list[str] = []
    papers_dir = root / PAPERS_DIR_REL
    m_path = manifest_path if manifest_path is not None else (root / MANIFEST_REL)

    # Check if unregistered images already exist even when manifest is absent/empty
    existing_images: list[Path] = []
    if papers_dir.is_dir():
        existing_images = sorted(
            p
            for p in papers_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )

    if not m_path.exists():
        if existing_images:
            for p in existing_images:
                errors.append(
                    f"[orphan] Unregistered image {p.relative_to(root).as_posix()} exists "
                    f"without {MANIFEST_REL.as_posix()}."
                )
            return errors, {"status": "missing_manifest_with_orphans", "registered": 0}
        return [], {"status": "scaffold", "registered": 0, "tier1": 0, "tier2": 0}

    try:
        data = json.loads(m_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return [f"[manifest] Failed to parse {m_path}: {exc}"], {
            "status": "parse_error",
            "registered": 0,
        }

    if not isinstance(data, dict) or not isinstance(data.get("figures"), list):
        return [f"[manifest] {m_path}: root must be a JSON object with a 'figures' list."], {
            "status": "invalid",
            "registered": 0,
        }

    figures: list[Any] = data["figures"]
    if not figures:
        if existing_images:
            for p in existing_images:
                errors.append(
                    f"[orphan] Unregistered image {p.relative_to(root).as_posix()} exists "
                    f"while MANIFEST.json figures list is empty."
                )
            return errors, {"status": "empty_manifest_with_orphans", "registered": 0}
        return [], {"status": "scaffold", "registered": 0, "tier1": 0, "tier2": 0}

    seen_ids: set[str] = set()
    registered_paths: set[Path] = set()
    tier1_files: dict[str, str] = {}
    tier2_files: dict[str, str] = {}
    tier1_count = 0
    tier2_count = 0
    svg_count = 0

    for idx, entry in enumerate(figures):
        if not isinstance(entry, dict):
            errors.append(f"[schema] figures[{idx}] must be a JSON object.")
            continue

        fig_id = str(entry.get("id") or f"figures[{idx}]").strip()

        # 1. Check 12 required fields
        missing_fields = [
            f
            for f in REQUIRED_FIELDS
            if f not in entry
            or entry[f] is None
            or (isinstance(entry[f], str) and not entry[f].strip())
        ]
        if missing_fields:
            errors.append(f"[schema] {fig_id}: missing required field(s): {missing_fields}")
            continue

        if fig_id in seen_ids:
            errors.append(f"[schema] {fig_id}: duplicate figure id.")
        seen_ids.add(fig_id)

        tier = _parse_tier(entry["tier"])
        if tier is None:
            errors.append(f"[schema] {fig_id}: invalid tier={entry['tier']!r} (expected 1 or 2).")
            continue
        if tier == 1:
            tier1_count += 1
        else:
            tier2_count += 1

        fmt = str(entry["format"]).strip().lower()
        if fmt not in ALLOWED_FORMATS:
            errors.append(
                f"[schema] {fig_id}: unsupported format={fmt!r} (allowed: {sorted(ALLOWED_FORMATS)})."
            )
            continue

        url = str(entry["url"]).strip()
        if not url.startswith(("https://", "http://")):
            errors.append(f"[schema] {fig_id}: url must start with http:// or https:// ({url!r}).")

        decl_w = entry["width"]
        decl_h = entry["height"]
        if not (_is_pos_num(decl_w) and _is_pos_num(decl_h)):
            errors.append(f"[schema] {fig_id}: width/height must be positive numbers.")
            continue

        decl_sha = str(entry["sha256"]).strip().lower()
        if not SHA256_RE.match(decl_sha):
            errors.append(f"[schema] {fig_id}: sha256 must be 64 lowercase hex chars ({decl_sha!r}).")

        # 2. License redlines & SA/NC flags
        _check_license_compliance(entry, fig_id, errors)

        # 3. Physical file integrity inside figures/papers/
        raw_file = str(entry["file"]).strip()
        file_path = _resolve_paper_file(papers_dir, raw_file)
        if file_path is None:
            errors.append(
                f"[file] {fig_id}: file path {raw_file!r} escapes {PAPERS_DIR_REL.as_posix()}."
            )
            continue

        if tier == 1:
            tier1_files[file_path.name] = fig_id
        elif tier == 2:
            tier2_files[file_path.name] = fig_id

        if file_path.is_symlink():
            errors.append(f"[file] {fig_id}: symlink forbidden ({raw_file!r}).")
            continue
        if not file_path.is_file():
            errors.append(f"[file] {fig_id}: physical file missing: {file_path.relative_to(root).as_posix()}")
            continue

        registered_paths.add(file_path.resolve())

        st = file_path.stat()
        if st.st_nlink != 1:
            errors.append(
                f"[file] {fig_id}: hardlink forbidden (st_nlink={st.st_nlink} != 1) on {raw_file!r}."
            )

        file_bytes = st.st_size
        if _is_int(entry.get("bytes")) and file_bytes != entry["bytes"]:
            errors.append(f"[file] {fig_id}: bytes={entry['bytes']} != actual {file_bytes}.")
        if _is_int(entry.get("file_bytes")) and file_bytes != entry["file_bytes"]:
            errors.append(f"[file] {fig_id}: file_bytes={entry['file_bytes']} != actual {file_bytes}.")

        actual_sha = sha256(file_path.read_bytes()).hexdigest()
        if actual_sha != decl_sha:
            errors.append(
                f"[file] {fig_id}: sha256 mismatch (manifest={decl_sha[:16]}... != actual={actual_sha[:16]}...)."
            )

        # Verify file extension matches declared format
        ext = file_path.suffix.lower().lstrip(".")
        ext_norm = "jpg" if ext == "jpeg" else ext
        fmt_norm = "jpg" if fmt == "jpeg" else fmt
        if ext_norm != fmt_norm:
            errors.append(
                f"[file] {fig_id}: file extension '.{ext}' does not match format={fmt!r}."
            )

        # 4. Format-specific physical inspection (PIL for PNG/JPG; XML/security for SVG)
        if fmt in RASTER_FORMATS:
            try:
                with Image.open(file_path) as img:
                    real_w, real_h = img.size
                    has_alpha = _has_alpha_channel(img)
                    pil_fmt = (img.format or "").upper()
            except Exception as exc:
                errors.append(f"[raster] {fig_id}: PIL failed to open {raw_file!r}: {exc}")
                continue

            if fmt_norm == "png" and pil_fmt != "PNG":
                errors.append(f"[raster] {fig_id}: declared png but actual PIL format is {pil_fmt!r}.")
            elif fmt_norm == "jpg" and pil_fmt != "JPEG":
                errors.append(f"[raster] {fig_id}: declared jpg/jpeg but actual PIL format is {pil_fmt!r}.")

            if real_w != int(decl_w) or real_h != int(decl_h):
                errors.append(
                    f"[raster] {fig_id}: PIL measured {real_w}x{real_h} != manifest {decl_w}x{decl_h}."
                )

            if tier == 1:
                if real_w < TIER1_MIN_WIDTH:
                    errors.append(
                        f"[tier1] {fig_id}: width={real_w}px < {TIER1_MIN_WIDTH}px minimum."
                    )
                ar = real_w / float(real_h)
                if not (TIER1_MIN_AR <= ar <= TIER1_MAX_AR):
                    errors.append(
                        f"[tier1] {fig_id}: aspect ratio {ar:.3f} ({real_w}x{real_h}) outside "
                        f"[{TIER1_MIN_AR}, {TIER1_MAX_AR}]."
                    )
                if file_bytes > TIER1_MAX_BYTES:
                    errors.append(
                        f"[tier1] {fig_id}: file size {file_bytes} B exceeds "
                        f"{TIER1_MAX_BYTES} B (450 KiB)."
                    )
                if has_alpha and not _is_sa_entry(entry):
                    errors.append(
                        f"[tier1] {fig_id}: non-SA raster image contains transparency/alpha channel "
                        f"(flatten onto white background to prevent dark-mode black artifacts)."
                    )
        elif fmt == "svg":
            svg_count += 1
            _check_svg_security(
                file_path,
                fig_id,
                tier,
                float(decl_w),
                float(decl_h),
                file_bytes,
                errors,
            )

    # 5. Check for unregistered orphan images under figures/papers/
    for img_path in existing_images:
        if img_path.resolve() not in registered_paths:
            errors.append(
                f"[orphan] {img_path.relative_to(root).as_posix()} is not registered in {MANIFEST_REL.as_posix()}."
            )

    # 6. Tier-2 PDF exclusion guard across chapters{,_en}/*.md
    chapters_scanned = _check_tier2_pdf_exclusion(root, tier2_files, errors)

    # 7. Positive ZH/EN chapter citation coverage in --strict mode (0 orphans)
    coverage_stats = (
        _check_positive_chapter_coverage(root, tier1_files, tier2_files, errors)
        if strict
        else {"coverage_dirs_checked": 0, "tier1_orphans": 0, "tier2_orphans": 0}
    )

    summary = {
        "status": "checked",
        "strict": strict,
        "registered": len(figures),
        "tier1": tier1_count,
        "tier2": tier2_count,
        "svgs": svg_count,
        "chapters_scanned_for_tier2": chapters_scanned,
        **coverage_stats,
        "error_count": len(errors),
    }
    return errors, summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Audit third-party paper figures in figures/papers/MANIFEST.json."
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Run full read-only audit (default behavior when invoked with no arguments).",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Enable strict mode (all hard gates are enforced by default).",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=ROOT,
        help="Repository root directory (defaults to parent of scripts/).",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Optional explicit path to MANIFEST.json.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="emit_json",
        help="Emit machine-readable JSON summary to stdout.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    errors, summary = run_audit(
        args.root.resolve(),
        manifest_path=args.manifest.resolve() if args.manifest else None,
        strict=args.strict,
    )

    if args.emit_json:
        print(json.dumps({"summary": summary, "errors": errors}, ensure_ascii=False, indent=2))
    else:
        if errors:
            for err in errors:
                print(f"[FAIL] {err}", file=sys.stderr)
            print(
                f"[FAIL] audit_paper_figures: {len(errors)} error(s) across "
                f"{summary.get('registered', 0)} registered figure(s).",
                file=sys.stderr,
            )
            return 1

        if summary.get("status") == "scaffold" and summary.get("registered") == 0:
            print("[OK] 0 registered paper figures (Wave 0 scaffold)")
        else:
            print(
                f"[OK] audit_paper_figures passed: {summary['registered']} figure(s) "
                f"(tier1={summary['tier1']}, tier2={summary['tier2']}, svgs={summary['svgs']}, "
                f"chapters_checked={summary['chapters_scanned_for_tier2']})."
            )
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
