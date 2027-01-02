#!/usr/bin/env python3
"""Read-only automated compliance & print-quality gate for third-party paper figures (N-04).

Pure Python stdlib + Pillow (``PIL``).

Supports dual policy modes for strict backward compatibility with v3.0 manifests
and regression tests while unlocking v4.0 adaptive layout classification:

- ``legacy_v3`` (default when ``policy_version`` is omitted and ``schema_version < 4``):
  enforces original v3.0 Tier-1 bounds (``width >= 900``, ``0.55 <= AR <= 2.60``,
  ``bytes <= 450 KiB``, non-SA no-alpha) and Tier-2 PDF exclusion.
- ``v4_adaptive`` (activated by ``"policy_version": "v4_adaptive"`` in MANIFEST.json,
  ``schema_version >= "4.0"``, or ``--policy v4_adaptive``):
  enforces adaptive ``L0/L1/L2/L3`` layout classification, blocks only extreme
  aspect ratios (``AR < 0.25`` or ``AR > 20.0``), raises default high-res size cap
  to ``4 MiB`` (configurable via ``--max-bytes`` or manifest ``max_bytes`` up to
  ``15 MiB``), relaxes raster minimum width to ``500 px`` (``height >= 120 px``),
  and lifts Tier-2 embedding restrictions while preserving strict provenance,
  SHA-256, license redline, and SVG security gates.

Additional v4.0 capabilities:
  - ``classify_layout_level(width, height)``: ``L0 / L1 / L2 / L3`` adaptive layout classifier.
  - ``--allow-staged-pool``: full integrity/hash/resolution/license/non-SA-alpha audit for
    entries with ``status == "staged_for_v4_chapter"`` without flagging chapter-coverage
    orphans prior to chapter integration; ``status == "active"`` entries remain
    strictly zero-orphan in ``--strict`` mode.
  - ``--composite-rgba``: optional lossless white-background (``#FFFFFF``) RGB
    compositing utility for RGBA/transparency PNGs (skips ShareAlike ``unmodified``
    originals by default) with automatic ``sha256`` / ``bytes`` manifest update.
  - ``--legacy-tier1-cap``: optional compatibility override forcing legacy Tier-1
    ``450 KiB`` and ``0.55 <= AR <= 2.60`` bounds while retaining full v4 resolution,
    AR, size, and non-SA zero-alpha enforcement on all embeddable figures (Tier-1 & Tier-2).

Usage:
  python scripts/audit_paper_figures.py
  python scripts/audit_paper_figures.py --check
  python scripts/audit_paper_figures.py --strict
  python scripts/audit_paper_figures.py --strict --allow-staged-pool
  python scripts/audit_paper_figures.py --composite-rgba --dry-run
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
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

# Policy identifiers
POLICY_LEGACY_V3 = "legacy_v3"
POLICY_V4_ADAPTIVE = "v4_adaptive"

# Entry lifecycle statuses
STATUS_ACTIVE = "active"
STATUS_STAGED_V4 = "staged_for_v4_chapter"
VALID_STATUSES = frozenset({STATUS_ACTIVE, STATUS_STAGED_V4})

# Adaptive layout level thresholds (L0..L3)
LAYOUT_L0_MIN_AR = 0.45
LAYOUT_L0_MAX_AR = 2.60
LAYOUT_L1_MAX_AR = 5.00
LAYOUT_L2_MAX_AR = 12.00
VALID_LAYOUT_LEVELS = frozenset({"L0", "L1", "L2", "L3"})

# Legacy v3 Tier-1 print hard bounds (aligned with R11-08 & R14-01)
TIER1_MIN_WIDTH = 900
TIER1_MIN_AR = 0.55
TIER1_MAX_AR = 2.60
TIER1_MAX_BYTES = 460_800  # 450 KiB

# v4.0 adaptive bounds (eliminates false rejections on wide/high-res primary paper figures)
V4_MIN_WIDTH = 500
V4_MIN_HEIGHT = 120
V4_MIN_AR = 0.25
V4_MAX_AR = 20.0
V4_DEFAULT_MAX_BYTES = 4 * 1024 * 1024  # 4 MiB
V4_HARD_MAX_BYTES_CAP = 15 * 1024 * 1024  # 15 MiB ceiling for manifest/CLI overrides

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
        "LICENSE.rst",
        "COPYING",
        "LICENSE-MIT",  # NVIDIA/personaplex
        "LICENSE-APACHE",
        "LICENSE-APACHE-2.0",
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


def classify_layout_level(width: float, height: float) -> str:
    """Classify a paper figure into adaptive layout tiers ``L0``..``L3`` by aspect ratio.

    - ``L0`` (standard illustration): ``0.45 <= AR <= 2.60`` (tall portraits ``AR < 0.45``
      also map to ``L0`` portrait height-capped layout; extreme ``AR < 0.25`` is gated separately).
    - ``L1`` (wide panoramic, Web lightbox + PDF full-width scale): ``2.60 < AR <= 5.00``.
    - ``L2`` (ultra-wide architecture/timeline, Web scroll lightbox + PDF landscape page):
      ``5.00 < AR <= 12.00``.
    - ``L3`` (extreme pipeline flowchart, Web scroll + PDF dual-panel split): ``AR > 12.00``.
    """
    if not (_is_pos_num(width) and _is_pos_num(height)):
        raise ValueError(f"width and height must be positive finite numbers, got ({width!r}, {height!r})")
    ar = float(width) / float(height)
    if ar <= LAYOUT_L0_MAX_AR:
        return "L0"
    if ar <= LAYOUT_L1_MAX_AR:
        return "L1"
    if ar <= LAYOUT_L2_MAX_AR:
        return "L2"
    return "L3"


def _parse_major_version(raw: Any) -> int | None:
    if raw is None:
        return None
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return int(raw)
    if isinstance(raw, str):
        m = re.match(r"^\s*v?(\d+)", raw)
        if m:
            return int(m.group(1))
    return None


def _resolve_policy(
    data: dict[str, Any],
    *,
    policy_override: str | None = None,
) -> str:
    """Determine active validation policy (``legacy_v3`` vs ``v4_adaptive``)."""
    if policy_override and policy_override != "auto":
        norm = policy_override.strip().lower()
        if norm in {POLICY_V4_ADAPTIVE, "v4", "v4.0"}:
            return POLICY_V4_ADAPTIVE
        if norm in {POLICY_LEGACY_V3, "v3", "legacy"}:
            return POLICY_LEGACY_V3

    raw_policy = str(data.get("policy_version") or "").strip().lower()
    if raw_policy:
        if raw_policy == POLICY_V4_ADAPTIVE or raw_policy.startswith("v4"):
            return POLICY_V4_ADAPTIVE
        if raw_policy == POLICY_LEGACY_V3 or raw_policy.startswith(("v3", "legacy")):
            return POLICY_LEGACY_V3

    major = _parse_major_version(data.get("schema_version"))
    if major is not None and major >= 4:
        return POLICY_V4_ADAPTIVE
    return POLICY_LEGACY_V3


def _resolve_v4_max_bytes(
    data: dict[str, Any],
    *,
    max_bytes_override: int | None = None,
    errors: list[str] | None = None,
) -> int:
    """Resolve effective v4 byte ceiling (default 4 MiB, capped at 15 MiB)."""
    candidate = max_bytes_override if max_bytes_override is not None else data.get("max_bytes")
    if candidate is None:
        return V4_DEFAULT_MAX_BYTES
    if not _is_int(candidate) or candidate <= 0:
        if errors is not None:
            errors.append(f"[manifest] invalid max_bytes={candidate!r} (expected positive integer).")
        return V4_DEFAULT_MAX_BYTES
    if candidate > V4_HARD_MAX_BYTES_CAP:
        if errors is not None:
            errors.append(
                f"[manifest] max_bytes={candidate} exceeds hard ceiling {V4_HARD_MAX_BYTES_CAP} B (15 MiB)."
            )
        return V4_HARD_MAX_BYTES_CAP
    return int(candidate)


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


def _is_external_link_only(entry: dict[str, Any]) -> bool:
    """Return True iff entry is explicitly marked external-link-only (not embedded in book)."""
    if entry.get("external_link_only") is True:
        return True
    for key in ("embed_policy", "embedding_policy", "delivery_mode", "tier_policy", "usage"):
        val = entry.get(key)
        if isinstance(val, str) and val.strip().lower() == "external_link_only":
            return True
    flags = entry.get("flags")
    if isinstance(flags, list):
        if any(str(x).strip().lower() == "external_link_only" for x in flags):
            return True
    return False


def _is_kimi_audio_entry(entry: dict[str, Any]) -> bool:
    haystack = " ".join(
        str(entry.get(k, ""))
        for k in ("repo", "source_repo", "url", "attribution", "id")
        if entry.get(k) is not None
    ).lower()
    return any(repo in haystack for repo in README_LICENSE_WHITELIST_REPOS)


def _check_license_compliance(
    entry: dict[str, Any],
    fig_id: str,
    errors: list[str],
    *,
    policy: str = POLICY_LEGACY_V3,
) -> None:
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

    if policy == POLICY_LEGACY_V3 and _is_nc_entry(entry) and entry.get("nc_isolated") is not True:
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


def composite_rgba_png(
    path: Path,
    background: tuple[int, int, int] = (255, 255, 255),
) -> tuple[bool, str, int]:
    """Losslessly composite a PNG with alpha/transparency onto an opaque RGB background.

    Returns ``(modified, sha256_hex, file_bytes)``. If the image has no alpha channel,
    the file is left untouched and ``modified`` is ``False``.
    """
    with Image.open(path) as img:
        if not _has_alpha_channel(img):
            raw = path.read_bytes()
            return False, sha256(raw).hexdigest(), len(raw)
        rgba = img.convert("RGBA")
        canvas = Image.new("RGB", rgba.size, background)
        canvas.paste(rgba, mask=rgba.getchannel("A"))

    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.stem}_rgba_", suffix=".png", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        os.close(fd)
        canvas.save(tmp_path, format="PNG", optimize=True)
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise

    raw = path.read_bytes()
    return True, sha256(raw).hexdigest(), len(raw)


def composite_manifest_rgba(
    root: Path = ROOT,
    *,
    manifest_path: Path | None = None,
    skip_sa: bool = True,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Composite transparent PNGs listed in MANIFEST.json onto ``#FFFFFF`` RGB and update SHA-256.

    ShareAlike (``⚠️SA``) entries with ``unmodified: true`` are skipped by default to
    preserve verbatim upstream bytes.
    """
    papers_dir = root / PAPERS_DIR_REL
    m_path = manifest_path if manifest_path is not None else (root / MANIFEST_REL)
    if not m_path.exists():
        return {"status": "missing_manifest", "converted": [], "skipped_sa": [], "errors": []}

    data = json.loads(m_path.read_text(encoding="utf-8"))
    figures = data.get("figures")
    if not isinstance(figures, list):
        return {
            "status": "invalid_manifest",
            "converted": [],
            "skipped_sa": [],
            "errors": [f"{m_path}: missing 'figures' list."],
        }

    converted: list[dict[str, Any]] = []
    skipped_sa: list[str] = []
    errors: list[str] = []
    mutated = False

    for entry in figures:
        if not isinstance(entry, dict):
            continue
        fig_id = str(entry.get("id") or "<unknown>").strip()
        fmt = str(entry.get("format") or "").strip().lower()
        if fmt != "png":
            continue
        raw_file = str(entry.get("file") or "").strip()
        if not raw_file:
            continue
        file_path = _resolve_paper_file(papers_dir, raw_file)
        if file_path is None or file_path.is_symlink() or not file_path.is_file():
            continue

        try:
            with Image.open(file_path) as img:
                has_alpha = _has_alpha_channel(img)
        except Exception as exc:
            errors.append(f"[composite-rgba] {fig_id}: PIL failed to inspect {raw_file!r}: {exc}")
            continue

        if not has_alpha:
            continue

        if skip_sa and _is_sa_entry(entry) and entry.get("unmodified") is True:
            skipped_sa.append(fig_id)
            continue

        old_sha = str(entry.get("sha256") or "")
        old_bytes = file_path.stat().st_size

        if dry_run:
            converted.append(
                {
                    "id": fig_id,
                    "file": raw_file,
                    "old_sha256": old_sha,
                    "new_sha256": "<dry-run>",
                    "old_bytes": old_bytes,
                    "new_bytes": old_bytes,
                }
            )
            continue

        modified, new_sha, new_bytes = composite_rgba_png(file_path)
        if modified:
            entry["sha256"] = new_sha
            if "bytes" in entry:
                entry["bytes"] = new_bytes
            if "file_bytes" in entry:
                entry["file_bytes"] = new_bytes
            mutated = True
            converted.append(
                {
                    "id": fig_id,
                    "file": raw_file,
                    "old_sha256": old_sha,
                    "new_sha256": new_sha,
                    "old_bytes": old_bytes,
                    "new_bytes": new_bytes,
                }
            )

    if mutated and not dry_run:
        fd, tmp_name = tempfile.mkstemp(prefix=".MANIFEST_", suffix=".json", dir=str(m_path.parent))
        tmp_path = Path(tmp_name)
        try:
            os.close(fd)
            tmp_path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            os.replace(tmp_path, m_path)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise

    return {
        "status": "dry_run" if dry_run else ("updated" if mutated else "unchanged"),
        "converted_count": len(converted),
        "converted": converted,
        "skipped_sa": skipped_sa,
        "errors": errors,
    }


def _resolve_paper_file(papers_dir: Path, raw_file: str) -> Path | None:
    """Resolve ``file`` inside ``figures/papers/`` safely (blocks path traversal)."""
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
    *,
    policy: str = POLICY_LEGACY_V3,
    legacy_tier1_cap: bool = False,
    v4_max_bytes: int = V4_DEFAULT_MAX_BYTES,
    external_link_only: bool = False,
) -> str | None:
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        errors.append(f"[svg] {fig_id}: failed to read UTF-8 SVG: {exc}")
        return None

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
        return None

    tag_local = root_el.tag.split("}")[-1].lower()
    if tag_local != "svg":
        errors.append(f"[svg] {fig_id}: root element is <{tag_local}>, expected <svg>.")

    layout_level: str | None = None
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
                    layout_level = classify_layout_level(vw, vh)
                    if abs(vw - declared_w) > 1.0 or abs(vh - declared_h) > 1.0:
                        errors.append(
                            f"[svg] {fig_id}: viewBox ({vw:g}x{vh:g}) does not match "
                            f"manifest ({declared_w:g}x{declared_h:g})."
                        )
                    ar = vw / vh
                    if policy == POLICY_LEGACY_V3:
                        if tier == 1:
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
                    elif not external_link_only:
                        if legacy_tier1_cap and tier == 1:
                            if not (TIER1_MIN_AR <= ar <= TIER1_MAX_AR):
                                errors.append(
                                    f"[svg] {fig_id}: Tier-1 SVG aspect ratio {ar:.3f} outside "
                                    f"[{TIER1_MIN_AR}, {TIER1_MAX_AR}]."
                                )
                            tier1_byte_cap = min(TIER1_MAX_BYTES, v4_max_bytes)
                            if file_bytes > tier1_byte_cap:
                                errors.append(
                                    f"[svg] {fig_id}: Tier-1 SVG size {file_bytes} B exceeds "
                                    f"{tier1_byte_cap} B."
                                )
                        else:
                            if not (V4_MIN_AR <= ar <= V4_MAX_AR):
                                errors.append(
                                    f"[svg] {fig_id}: SVG aspect ratio {ar:.3f} outside "
                                    f"extreme bounds [{V4_MIN_AR}, {V4_MAX_AR}]."
                                )
                            if file_bytes > v4_max_bytes:
                                errors.append(
                                    f"[svg] {fig_id}: SVG size {file_bytes} B exceeds "
                                    f"{v4_max_bytes} B ({v4_max_bytes / (1024 * 1024):.2f} MiB)."
                                )

    # Check every XML element attribute & text for non-namespace external http(s):// loads
    for el in root_el.iter():
        for attr_name, attr_val in el.attrib.items():
            if not attr_val:
                continue
            local_attr = attr_name.split("}")[-1].lower()
            for url in SVG_EXTERNAL_URL_RE.findall(attr_val):
                if local_attr == "xmlns" or attr_name.startswith("xmlns"):
                    if any(url.startswith(pref) for pref in ALLOWED_SVG_XMLNS_PREFIXES):
                        continue
                errors.append(
                    f"[svg] {fig_id}: external resource URL {url!r} forbidden in attribute {attr_name!r}."
                )
        if el.text and SVG_EXTERNAL_URL_RE.search(el.text):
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

    return layout_level


def _extract_papers_rel(target: str) -> str | None:
    clean = target.split("#", 1)[0].split("?", 1)[0]
    marker = "figures/papers/"
    idx = clean.find(marker)
    if idx == -1:
        return None
    return clean[idx + len(marker) :].lstrip("/")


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
    tier1_entries: list[tuple[str, str, str]],
    tier2_entries: list[tuple[str, str, str]],
    errors: list[str],
    *,
    policy: str = POLICY_LEGACY_V3,
) -> dict[str, int]:
    """In ``--strict`` mode, require active figures to be referenced in both ``chapters/*.md``
    and ``chapters_en/*.md`` (0 orphans).

    - In ``legacy_v3``: Tier-1 must be embedded as an image; Tier-2 must be linked.
    - In ``v4_adaptive``: Tier-1 must be embedded; Tier-2 (unblocked for print) passes
      when either embedded as an image or linked in chapters.

    Skips gracefully on minimal synthetic figure-only test roots without chapters dirs.
    """
    is_main_repo = root.resolve() == ROOT.resolve()
    zh_dir = root / "chapters"
    en_dir = root / "chapters_en"
    stage = ""
    manifest_file = root / "scripts" / "book_manifest.json"
    if manifest_file.is_file():
        try:
            bm = json.loads(manifest_file.read_text(encoding="utf-8"))
            if isinstance(bm, dict):
                stage = str(bm.get("workflow_stage") or "").strip().lower()
        except Exception:
            stage = ""
    check_dirs: list[tuple[str, Path]] = []
    if is_main_repo or zh_dir.is_dir():
        check_dirs.append(("chapters", zh_dir))
    if stage != "zh_rewrite" and (is_main_repo or en_dir.is_dir()):
        check_dirs.append(("chapters_en", en_dir))
    if not check_dirs:
        return {"coverage_dirs_checked": 0, "tier1_orphans": 0, "tier2_orphans": 0}

    tier1_orphans = 0
    tier2_orphans = 0
    for label, ch_dir in check_dirs:
        embedded_names: set[str] = set()
        embedded_rels: set[str] = set()
        linked_names: set[str] = set()
        linked_rels: set[str] = set()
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
                    rel_p = _extract_papers_rel(m.group("target"))
                    if rel_p:
                        embedded_rels.add(rel_p)
                        embedded_names.add(Path(rel_p).name)
                for m in HTML_IMG_SRC_RE.finditer(line):
                    raw_src = m.group(1) or m.group(2) or m.group(3) or ""
                    rel_p = _extract_papers_rel(raw_src)
                    if rel_p:
                        embedded_rels.add(rel_p)
                        embedded_names.add(Path(rel_p).name)
                for m in MD_LINK_RE.finditer(line):
                    rel_p = _extract_papers_rel(m.group("target"))
                    if rel_p:
                        linked_rels.add(rel_p)
                        linked_names.add(Path(rel_p).name)
                for m in HTML_A_HREF_RE.finditer(line):
                    raw_href = m.group(1) or m.group(2) or m.group(3) or ""
                    rel_p = _extract_papers_rel(raw_href)
                    if rel_p:
                        linked_rels.add(rel_p)
                        linked_names.add(Path(rel_p).name)

        for fig_id, rel_p, basename in sorted(tier1_entries, key=lambda x: x[0]):
            if rel_p not in embedded_rels and basename not in embedded_names:
                tier1_orphans += 1
                errors.append(
                    f"[coverage] {fig_id} ({basename}): Tier-1 paper figure is not embedded "
                    f"as a Markdown image in {label}/*.md (0 orphans allowed in --strict)."
                )
        for fig_id, rel_p, basename in sorted(tier2_entries, key=lambda x: x[0]):
            is_linked = rel_p in linked_rels or basename in linked_names
            is_embedded = rel_p in embedded_rels or basename in embedded_names
            covered = (is_linked or is_embedded) if policy == POLICY_V4_ADAPTIVE else is_linked
            if not covered:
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
    policy: str | None = None,
    legacy_tier1_cap: bool = False,
    allow_staged_pool: bool = False,
    max_bytes: int | None = None,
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
        return [], {
            "status": "scaffold",
            "policy": POLICY_LEGACY_V3,
            "registered": 0,
            "tier1": 0,
            "tier2": 0,
            "layout_levels": {"L0": 0, "L1": 0, "L2": 0, "L3": 0},
        }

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

    effective_policy = _resolve_policy(data, policy_override=policy)
    v4_max_bytes = _resolve_v4_max_bytes(data, max_bytes_override=max_bytes, errors=errors)

    figures: list[Any] = data["figures"]
    if not figures:
        if existing_images:
            for p in existing_images:
                errors.append(
                    f"[orphan] Unregistered image {p.relative_to(root).as_posix()} exists "
                    f"while MANIFEST.json figures list is empty."
                )
            return errors, {"status": "empty_manifest_with_orphans", "registered": 0}
        return [], {
            "status": "scaffold",
            "policy": effective_policy,
            "registered": 0,
            "tier1": 0,
            "tier2": 0,
            "layout_levels": {"L0": 0, "L1": 0, "L2": 0, "L3": 0},
        }

    seen_ids: set[str] = set()
    registered_paths: set[Path] = set()
    tier2_files_for_guard: dict[str, str] = {}
    external_only_files_for_guard: dict[str, str] = {}
    tier1_coverage_entries: list[tuple[str, str, str]] = []
    tier2_coverage_entries: list[tuple[str, str, str]] = []
    tier1_count = 0
    tier2_count = 0
    svg_count = 0
    active_count = 0
    staged_count = 0
    staged_exempted_count = 0
    alpha_count = 0
    compact_width_count = 0
    layout_levels: dict[str, int] = {"L0": 0, "L1": 0, "L2": 0, "L3": 0}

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

        raw_status = entry.get("status")
        entry_status = STATUS_ACTIVE if raw_status is None else str(raw_status).strip()
        if entry_status not in VALID_STATUSES:
            errors.append(
                f"[schema] {fig_id}: invalid status={raw_status!r} "
                f"(allowed: {sorted(VALID_STATUSES)})."
            )
            continue
        if entry_status == STATUS_STAGED_V4:
            staged_count += 1
        else:
            active_count += 1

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

        decl_layout = entry.get("layout_level")
        if decl_layout is not None:
            decl_layout_str = str(decl_layout).strip()
            if decl_layout_str not in VALID_LAYOUT_LEVELS:
                errors.append(
                    f"[schema] {fig_id}: invalid layout_level={decl_layout!r} "
                    f"(expected one of {sorted(VALID_LAYOUT_LEVELS)})."
                )
        else:
            decl_layout_str = None

        decl_sha = str(entry["sha256"]).strip().lower()
        if not SHA256_RE.match(decl_sha):
            errors.append(f"[schema] {fig_id}: sha256 must be 64 lowercase hex chars ({decl_sha!r}).")

        # 2. License redlines & SA/NC flags
        _check_license_compliance(entry, fig_id, errors, policy=effective_policy)

        # 3. Physical file integrity inside figures/papers/
        raw_file = str(entry["file"]).strip()
        file_path = _resolve_paper_file(papers_dir, raw_file)
        if file_path is None:
            errors.append(
                f"[file] {fig_id}: file path {raw_file!r} escapes {PAPERS_DIR_REL.as_posix()}."
            )
            continue

        rel_inside_papers = file_path.relative_to(papers_dir).as_posix()
        is_external_only = _is_external_link_only(entry)
        if tier == 2:
            tier2_files_for_guard[file_path.name] = fig_id
        if is_external_only:
            external_only_files_for_guard[file_path.name] = fig_id

        # Track chapter-coverage obligations (staged entries exempt only when --allow-staged-pool is set)
        if entry_status == STATUS_STAGED_V4 and allow_staged_pool:
            staged_exempted_count += 1
        elif tier == 1:
            tier1_coverage_entries.append((fig_id, rel_inside_papers, file_path.name))
        else:
            tier2_coverage_entries.append((fig_id, rel_inside_papers, file_path.name))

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
        measured_layout: str | None = None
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

            if real_w > 0 and real_h > 0:
                measured_layout = classify_layout_level(real_w, real_h)
                layout_levels[measured_layout] += 1
                if decl_layout_str is not None and decl_layout_str in VALID_LAYOUT_LEVELS:
                    if decl_layout_str != measured_layout:
                        errors.append(
                            f"[layout] {fig_id}: declared layout_level={decl_layout_str!r} != "
                            f"measured {measured_layout!r} ({real_w}x{real_h}, AR={real_w / float(real_h):.3f})."
                        )

            if has_alpha:
                alpha_count += 1
            if V4_MIN_WIDTH <= real_w < TIER1_MIN_WIDTH:
                compact_width_count += 1

            ar = real_w / float(real_h) if real_h > 0 else 0.0

            if effective_policy == POLICY_LEGACY_V3:
                if tier == 1:
                    if real_w < TIER1_MIN_WIDTH:
                        errors.append(
                            f"[tier1] {fig_id}: width={real_w}px < {TIER1_MIN_WIDTH}px minimum."
                        )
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
            elif not is_external_only:
                # v4_adaptive gates: enforce unified resolution, AR, byte cap, and non-SA zero-alpha
                # on ALL embeddable figures (both Tier-1 and Tier-2), even under --legacy-tier1-cap
                # or --allow-staged-pool.
                if legacy_tier1_cap and tier == 1:
                    if real_w < TIER1_MIN_WIDTH:
                        errors.append(
                            f"[tier1] {fig_id}: width={real_w}px < {TIER1_MIN_WIDTH}px minimum."
                        )
                    if real_h < V4_MIN_HEIGHT:
                        errors.append(
                            f"[v4-raster] {fig_id}: resolution {real_w}x{real_h} below v4 minimum "
                            f"({V4_MIN_WIDTH}x{V4_MIN_HEIGHT})."
                        )
                    if not (TIER1_MIN_AR <= ar <= TIER1_MAX_AR):
                        errors.append(
                            f"[tier1] {fig_id}: aspect ratio {ar:.3f} ({real_w}x{real_h}) outside "
                            f"[{TIER1_MIN_AR}, {TIER1_MAX_AR}]."
                        )
                    tier1_byte_cap = min(TIER1_MAX_BYTES, v4_max_bytes)
                    if file_bytes > tier1_byte_cap:
                        errors.append(
                            f"[tier1] {fig_id}: file size {file_bytes} B exceeds "
                            f"{tier1_byte_cap} B."
                        )
                else:
                    if real_w < V4_MIN_WIDTH or real_h < V4_MIN_HEIGHT:
                        errors.append(
                            f"[v4-raster] {fig_id}: resolution {real_w}x{real_h} below v4 minimum "
                            f"({V4_MIN_WIDTH}x{V4_MIN_HEIGHT})."
                        )
                    if not (V4_MIN_AR <= ar <= V4_MAX_AR):
                        errors.append(
                            f"[v4-layout] {fig_id}: extreme aspect ratio {ar:.3f} ({real_w}x{real_h}) "
                            f"outside [{V4_MIN_AR}, {V4_MAX_AR}]."
                        )
                    if file_bytes > v4_max_bytes:
                        errors.append(
                            f"[v4-size] {fig_id}: file size {file_bytes} B exceeds "
                            f"{v4_max_bytes} B ({v4_max_bytes / (1024 * 1024):.2f} MiB)."
                        )
                if has_alpha and not _is_sa_entry(entry):
                    errors.append(
                        f"[v4-alpha] {fig_id}: non-SA raster image contains transparency/alpha channel "
                        f"(run --composite-rgba to flatten onto #FFFFFF RGB)."
                    )

        elif fmt == "svg":
            svg_count += 1
            measured_layout = _check_svg_security(
                file_path,
                fig_id,
                tier,
                float(decl_w),
                float(decl_h),
                file_bytes,
                errors,
                policy=effective_policy,
                legacy_tier1_cap=legacy_tier1_cap,
                v4_max_bytes=v4_max_bytes,
                external_link_only=is_external_only,
            )
            if measured_layout is not None:
                layout_levels[measured_layout] += 1
                if decl_layout_str is not None and decl_layout_str in VALID_LAYOUT_LEVELS:
                    if decl_layout_str != measured_layout:
                        errors.append(
                            f"[layout] {fig_id}: declared layout_level={decl_layout_str!r} != "
                            f"measured {measured_layout!r} (SVG {decl_w:g}x{decl_h:g})."
                        )

    # 5. Check for unregistered orphan images under figures/papers/
    for img_path in existing_images:
        if img_path.resolve() not in registered_paths:
            errors.append(
                f"[orphan] {img_path.relative_to(root).as_posix()} is not registered in {MANIFEST_REL.as_posix()}."
            )

    # 6. Tier-2 / external_link_only PDF exclusion guard
    if effective_policy == POLICY_LEGACY_V3:
        guarded_files = {**tier2_files_for_guard, **external_only_files_for_guard}
        chapters_scanned = _check_tier2_pdf_exclusion(root, guarded_files, errors)
    elif external_only_files_for_guard:
        chapters_scanned = _check_tier2_pdf_exclusion(root, external_only_files_for_guard, errors)
    else:
        chapters_scanned = 0

    # 7. Positive ZH/EN chapter citation coverage in --strict mode (0 orphans for active entries)
    coverage_stats = (
        _check_positive_chapter_coverage(
            root,
            tier1_coverage_entries,
            tier2_coverage_entries,
            errors,
            policy=effective_policy,
        )
        if strict
        else {"coverage_dirs_checked": 0, "tier1_orphans": 0, "tier2_orphans": 0}
    )

    summary = {
        "status": "checked",
        "policy": effective_policy,
        "legacy_tier1_cap": legacy_tier1_cap,
        "allow_staged_pool": allow_staged_pool,
        "strict": strict,
        "registered": len(figures),
        "active": active_count,
        "staged_for_v4_chapter": staged_count,
        "staged_exempted_from_coverage": staged_exempted_count,
        "tier1": tier1_count,
        "tier2": tier2_count,
        "svgs": svg_count,
        "alpha_count": alpha_count,
        "compact_width_count": compact_width_count,
        "layout_levels": layout_levels,
        "v4_max_bytes": v4_max_bytes,
        "chapters_scanned_for_tier2": chapters_scanned,
        **coverage_stats,
        "error_count": len(errors),
    }
    return errors, summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Audit third-party paper figures in figures/papers/MANIFEST.json (Guard N-04)."
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Run full read-only audit (default behavior when invoked with no arguments).",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Enable strict mode (enforces 0-orphan ZH/EN chapter coverage for active figures).",
    )
    parser.add_argument(
        "--policy",
        choices=("auto", POLICY_LEGACY_V3, POLICY_V4_ADAPTIVE),
        default="auto",
        help=(
            "Policy mode: 'auto' detects from manifest policy_version/schema_version "
            "(defaults to legacy_v3 for backward compatibility); 'v4_adaptive' enables L0-L3 gates."
        ),
    )
    parser.add_argument(
        "--legacy-tier1-cap",
        action="store_true",
        help="Enforce legacy Tier-1 bounds (450 KiB and 0.55 <= AR <= 2.60) even on v4 manifests.",
    )
    parser.add_argument(
        "--max-bytes",
        type=int,
        default=None,
        help="Optional byte ceiling override for v4_adaptive mode (default: 4 MiB, max: 15 MiB).",
    )
    parser.add_argument(
        "--allow-staged-pool",
        action="store_true",
        help=(
            "Audit entries with status='staged_for_v4_chapter' for file/SHA/resolution/license "
            "integrity without flagging chapter-coverage orphans in --strict mode."
        ),
    )
    parser.add_argument(
        "--composite-rgba",
        action="store_true",
        help=(
            "Losslessly composite transparent non-SA PNGs in MANIFEST.json onto #FFFFFF RGB "
            "and update their sha256/bytes entries."
        ),
    )
    parser.add_argument(
        "--include-sa",
        action="store_true",
        help="When used with --composite-rgba, also composite ShareAlike (unmodified) PNGs.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview --composite-rgba actions without modifying files or MANIFEST.json.",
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
    resolved_root = args.root.resolve()
    resolved_manifest = args.manifest.resolve() if args.manifest else None

    composite_report: dict[str, Any] | None = None
    if args.composite_rgba:
        composite_report = composite_manifest_rgba(
            resolved_root,
            manifest_path=resolved_manifest,
            skip_sa=not args.include_sa,
            dry_run=args.dry_run,
        )
        if composite_report.get("errors"):
            if args.emit_json:
                print(json.dumps({"composite_rgba": composite_report}, ensure_ascii=False, indent=2))
            else:
                for err in composite_report["errors"]:
                    print(f"[FAIL] {err}", file=sys.stderr)
            return 1
        if not (args.check or args.strict):
            if args.emit_json:
                print(json.dumps({"composite_rgba": composite_report}, ensure_ascii=False, indent=2))
            else:
                print(
                    f"[OK] composite_rgba ({composite_report['status']}): "
                    f"converted={composite_report['converted_count']}, "
                    f"skipped_sa={len(composite_report['skipped_sa'])}."
                )
            return 0

    errors, summary = run_audit(
        resolved_root,
        manifest_path=resolved_manifest,
        strict=args.strict,
        policy=args.policy,
        legacy_tier1_cap=args.legacy_tier1_cap,
        allow_staged_pool=args.allow_staged_pool,
        max_bytes=args.max_bytes,
    )

    if args.emit_json:
        payload: dict[str, Any] = {"summary": summary, "errors": errors}
        if composite_report is not None:
            payload["composite_rgba"] = composite_report
        print(json.dumps(payload, ensure_ascii=False, indent=2))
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
            lv = summary["layout_levels"]
            staged_note = (
                f", staged={summary['staged_for_v4_chapter']}"
                if summary.get("staged_for_v4_chapter")
                else ""
            )
            cov_dirs = summary.get("coverage_dirs_checked", 0)
            print(
                f"[OK] audit_paper_figures passed: {summary['registered']} figure(s) "
                f"(policy={summary['policy']}, active={summary.get('active', summary['registered'])}, "
                f"tier1={summary['tier1']}, tier2={summary['tier2']}, "
                f"svgs={summary['svgs']}{staged_note}, "
                f"layout=L0:{lv['L0']}/L1:{lv['L1']}/L2:{lv['L2']}/L3:{lv['L3']}, "
                f"tier2_guard_chapters={summary['chapters_scanned_for_tier2']}, "
                f"coverage_dirs_checked={cov_dirs})."
            )
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
