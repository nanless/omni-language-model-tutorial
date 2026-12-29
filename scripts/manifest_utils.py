"""Shared loader for scripts/book_manifest.json (Single Source of Truth)."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from codes.chapters.ch00.io_contracts import strict_json_loads

MANIFEST_PATH = ROOT / "scripts" / "book_manifest.json"
VALID_CODE_PKG_RE = re.compile(r"^(?:ch[0-9]{2}|appendix_[abc])$")
CHAPTER_NUM_PREFIX_RE = re.compile(r"^([0-9]{2}[a-z]?)_")
ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

DEFAULT_EDITION_CUTOFF_DATE = "2026-12-25"
DEFAULT_WORKFLOW_STAGE = "zh_rewrite"
VALID_WORKFLOW_STAGES = frozenset({"zh_rewrite", "bilingual_release"})
DEFAULT_PDF_DELIVERY_MODE = "local"
VALID_PDF_DELIVERY_MODES = frozenset({"local", "release-manifest"})

# v3.0 9-volume mutually exclusive equation prefix grammar (90 file-level prefixes, R14-04 §4.3):
# Vol.0: 0, 0a..0c (4) | Ch01-37: 1..37 (37) | AppA-C: A, B, C (3) |
# Vol.7 exercises: S1..S38 (38) | Vol.8 handbooks: H0..H7 (8) => 90 unique namespaces.
V3_EQ_PREFIX_PAT = r"(?:0[a-c]?|[1-9]|[12]\d|3[0-7]|[ABC]|S(?:[1-9]|[12]\d|3[0-8])|H[0-7])"
V3_EQ_PREFIX_RE = re.compile(rf"^{V3_EQ_PREFIX_PAT}$")

DEFAULT_FIGURE_HOST_DIRS: tuple[str, ...] = (
    "chapters/",
    "exercises/",
    "docs/extensions/",
    "ecosystem/",
)

DEFAULT_QUALITY_FLOORS: dict[str, int] = {
    "min_chapters": 26,
    "min_research_handbooks": 8,
    "min_browser_labs": 6,
    "min_micro_simulators": 11,
    "min_micro_toys": 14,
    "min_figures": 169,
    "min_quant_reports": 99,
    "min_exercises": 338,
    "min_equations": 150,
    "pdf_min_pages": 320,
    "pdf_min_formulas": 2500,
    "min_audio_wavs": 112,
    "min_bundled_audio_wavs": 139,
    "min_site_audio_players": 157,
    "min_language_bar_docs": 86,
    "min_lockfile_pinned": 268,
}

STANDALONE_SITE_PAGES: tuple[str, ...] = (
    "index.html",
    "labs.html",
    "glossary.html",
    "ecosystem.html",
    "architectures.html",
)


def load_manifest(root: Path | None = None) -> dict:
    path = (Path(root) / "scripts" / "book_manifest.json") if root is not None else MANIFEST_PATH
    return strict_json_loads(path.read_bytes())


def edition_cutoff_date(manifest: dict | None = None) -> str:
    data = load_manifest() if manifest is None else manifest
    val = data.get("edition_cutoff_date")
    if val is None:
        return DEFAULT_EDITION_CUTOFF_DATE
    if not isinstance(val, str) or not ISO_DATE_RE.fullmatch(val):
        raise ValueError(f"Invalid edition_cutoff_date in book_manifest.json: {val!r}")
    return val


def workflow_stage(manifest: dict | None = None) -> str:
    data = load_manifest() if manifest is None else manifest
    val = data.get("workflow_stage")
    if val is None:
        return DEFAULT_WORKFLOW_STAGE
    if not isinstance(val, str) or val not in VALID_WORKFLOW_STAGES:
        raise ValueError(
            f"Invalid workflow_stage in book_manifest.json: {val!r} "
            f"(expected one of {sorted(VALID_WORKFLOW_STAGES)})"
        )
    return val


def quality_floors(manifest: dict | None = None) -> dict[str, int]:
    data = load_manifest() if manifest is None else manifest
    raw = data.get("quality_floors")
    merged = dict(DEFAULT_QUALITY_FLOORS)
    if isinstance(raw, dict):
        for key, value in raw.items():
            if isinstance(value, int) and not isinstance(value, bool):
                merged[key] = value
    if is_v3_active(data):
        v3_raw = v3_architecture(data).get("quality_floors_v3")
        if isinstance(v3_raw, dict):
            for key, value in v3_raw.items():
                if isinstance(value, int) and not isinstance(value, bool):
                    merged[key] = value
    return merged


def authored_chapters(manifest: dict | None = None) -> list[dict]:
    data = manifest or load_manifest()
    return [ch for ch in data["chapters"] if ch.get("authored")]


def authored_research(manifest: dict | None = None) -> list[dict]:
    data = manifest or load_manifest()
    return [hb for hb in data["research_handbooks"] if hb.get("authored")]


def authored_labs(manifest: dict | None = None) -> list[dict]:
    data = manifest or load_manifest()
    return [lab for lab in data["browser_labs"] if lab.get("authored")]


def authored_micro_simulators(manifest: dict | None = None) -> list[dict]:
    data = manifest or load_manifest()
    return [sim for sim in data.get("micro_simulators", []) if sim.get("authored")]


def authored_micro_toys(manifest: dict | None = None) -> list[dict]:
    data = manifest or load_manifest()
    return [toy for toy in data.get("micro_toys", []) if toy.get("authored", True)]


def authored_figures(manifest: dict | None = None) -> list[dict]:
    data = manifest or load_manifest()
    return [fig for fig in data["figures"] if fig.get("authored")]


def v2_architecture(manifest: dict | None = None) -> dict:
    data = manifest or load_manifest()
    arch = data.get("v2_architecture")
    return arch if isinstance(arch, dict) else {}


def v3_architecture(manifest: dict | None = None) -> dict:
    data = manifest if manifest is not None else load_manifest()
    arch = data.get("v3_architecture")
    return arch if isinstance(arch, dict) else {}


def is_v3_active(manifest: dict | None = None) -> bool:
    return v3_architecture(manifest).get("active") is True


def active_architecture(manifest: dict | None = None) -> dict:
    data = manifest if manifest is not None else load_manifest()
    return v3_architecture(data) if is_v3_active(data) else v2_architecture(data)


def pdf_delivery_mode(manifest: dict | None = None) -> str:
    data = load_manifest() if manifest is None else manifest
    val = data.get("pdf_delivery_mode")
    if val is None:
        return DEFAULT_PDF_DELIVERY_MODE
    if not isinstance(val, str) or val not in VALID_PDF_DELIVERY_MODES:
        raise ValueError(
            f"Invalid pdf_delivery_mode in book_manifest.json: {val!r} "
            f"(expected one of {sorted(VALID_PDF_DELIVERY_MODES)})"
        )
    return val


def pdf_volumes(manifest: dict | None = None) -> dict[str, dict]:
    data = load_manifest() if manifest is None else manifest
    vols = active_architecture(data).get("pdf_volumes")
    if not isinstance(vols, dict) or not vols:
        vols = v2_architecture(data).get("pdf_volumes")
    return vols if isinstance(vols, dict) else {}


def active_volume_keys(manifest: dict | None = None) -> list[str]:
    vols = active_architecture(manifest).get("pdf_volumes")
    return list(vols.keys()) if isinstance(vols, dict) else []


def volume_pdf_gates(manifest: dict | None = None, volume_key: str = "") -> dict[str, int | float]:
    """Return per-volume PDF quality gates for `volume_key`.

    Searches active architecture first, then falls back to `v3_architecture` and
    `v2_architecture` so v3 gates can be validated even while `v3_architecture.active`
    remains `false`. For legacy v2 volumes without an explicit `pdf_gates` block,
    synthesizes compatible defaults from `quality_floors` and `pdf_max_bytes`.
    """
    data = load_manifest() if manifest is None else manifest
    if not isinstance(volume_key, str) or not volume_key:
        raise KeyError(f"Unknown volume_key in book_manifest.json: {volume_key!r}")

    vol_spec: dict | None = None
    for arch in (active_architecture(data), v3_architecture(data), v2_architecture(data)):
        vols = arch.get("pdf_volumes") if isinstance(arch, dict) else None
        if isinstance(vols, dict) and volume_key in vols and isinstance(vols[volume_key], dict):
            vol_spec = vols[volume_key]
            break

    if vol_spec is None:
        raise KeyError(f"Unknown volume_key in book_manifest.json: {volume_key!r}")

    explicit = vol_spec.get("pdf_gates")
    if isinstance(explicit, dict) and explicit:
        return dict(explicit)

    floors = quality_floors(data)
    max_bytes = data.get("pdf_max_bytes")
    return {
        "min_pages": int(floors["pdf_min_pages"]),
        "min_formulas": int(floors["pdf_min_formulas"]),
        "max_bytes": int(max_bytes) if isinstance(max_bytes, int) and not isinstance(max_bytes, bool) else 52428800,
        "min_ctm": 0.74,
    }


def retired_lab_redirects(manifest: dict | None = None) -> dict[str, dict]:
    """Return retired browser-lab redirect specifications (`sim02/sim14/sim18/sim19`)."""
    data = load_manifest() if manifest is None else manifest
    raw = v3_architecture(data).get("retired_lab_redirects")
    if not isinstance(raw, dict):
        raw = data.get("retired_lab_redirects")
    if not isinstance(raw, dict):
        return {}
    return copy.deepcopy(raw)


def all_appendix_entries(manifest: dict | None = None) -> list[dict]:
    """Return all authored appendix chapter entries from `book_manifest.json`."""
    entries: list[dict] = []
    for ch in authored_chapters(manifest):
        cid = str(ch.get("id", ""))
        fname = str(ch.get("file", ""))
        if cid.startswith("appendix_") or "appendix" in fname.lower():
            entries.append(ch)
    return entries


def valid_figure_host_dirs(manifest: dict | None = None) -> tuple[str, ...]:
    """Return normalized repository-relative directories allowed to host/reference figures."""
    data = load_manifest() if manifest is None else manifest
    dirs: list[str] = list(DEFAULT_FIGURE_HOST_DIRS)
    v3 = v3_architecture(data)
    for key in ("extension_pages", "ecosystem_pages"):
        pages = v3.get(key)
        if not isinstance(pages, list):
            continue
        for page in pages:
            if not isinstance(page, str) or "/" not in page:
                continue
            parent = page.rsplit("/", 1)[0].strip("/") + "/"
            if parent and parent not in dirs:
                dirs.append(parent)
    return tuple(dirs)


def v3_equation_prefix_regex() -> re.Pattern[str]:
    """Return the compiled regex matching the 90 mutually exclusive v3 equation prefixes."""
    return V3_EQ_PREFIX_RE


def authored_exercise_docs(manifest: dict | None = None) -> list[dict]:
    """Return authored standalone exercise-book entries from the active architecture (v3 or v2)."""
    data = load_manifest() if manifest is None else manifest
    arch = active_architecture(data)
    raw_books = arch.get("exercise_books") if isinstance(arch, dict) else None
    if not isinstance(raw_books, list):
        v2_arch = v2_architecture(data)
        raw_books = v2_arch.get("exercise_books") if isinstance(v2_arch, dict) else None
    if not isinstance(raw_books, list):
        raw_books = data.get("exercise_books", [])
    if not isinstance(raw_books, list):
        return []
    return [doc for doc in raw_books if isinstance(doc, dict) and doc.get("authored", True)]


def exercise_doc_path(entry: dict, *, english: bool = False, root: Path = ROOT) -> Path:
    """Resolve the Markdown source path of a standalone exercise book under exercises/ or exercises_en/."""
    base_dir = Path(root) / ("exercises_en" if english else "exercises")
    raw = str(entry["file_en"] if english and entry.get("file_en") else entry["file"])
    p = Path(raw)
    if p.is_absolute():
        return p
    if english and raw.startswith("exercises/"):
        return Path(root) / ("exercises_en/" + raw[len("exercises/") :])
    if raw.startswith(("exercises/", "exercises_en/")):
        return Path(root) / raw
    return base_dir / raw


def chapters_by_id(manifest: dict | None = None) -> dict[str, dict]:
    by_id: dict[str, dict] = {}
    for ch in authored_chapters(manifest):
        cid = str(ch["id"])
        if cid in by_id:
            raise ValueError(f"Duplicate chapter id in book_manifest.json: {cid!r}")
        by_id[cid] = ch
    return by_id


def chapter_by_id(doc_id: str, manifest: dict | None = None) -> dict:
    by_id = chapters_by_id(manifest)
    if doc_id not in by_id:
        raise KeyError(f"Unknown chapter doc_id in book_manifest.json: {doc_id!r}")
    return by_id[doc_id]


def validate_chapter_code_pkg(entry: dict, *, root: Path = ROOT) -> str | None:
    if "code_pkg" not in entry:
        raise ValueError(f"Chapter {entry.get('id')!r} is missing required 'code_pkg' field")
    pkg = entry["code_pkg"]
    if pkg is None:
        return None
    if not isinstance(pkg, str) or not VALID_CODE_PKG_RE.fullmatch(pkg):
        raise ValueError(f"Chapter {entry.get('id')!r} has invalid code_pkg={pkg!r}")
    pkg_dir = Path(root) / "codes" / "chapters" / pkg
    if not pkg_dir.is_dir():
        raise ValueError(f"Chapter {entry.get('id')!r} code_pkg directory missing: {pkg_dir}")
    return pkg


def chapter_code_pkg(doc_id: str, manifest: dict | None = None, *, root: Path = ROOT) -> str | None:
    entry = chapter_by_id(doc_id, manifest)
    return validate_chapter_code_pkg(entry, root=root)


def chapters_by_code_pkg(code_pkg: str, manifest: dict | None = None) -> list[dict]:
    if not isinstance(code_pkg, str) or not VALID_CODE_PKG_RE.fullmatch(code_pkg):
        raise ValueError(f"Invalid code_pkg query: {code_pkg!r}")
    matches = [ch for ch in authored_chapters(manifest) if ch.get("code_pkg") == code_pkg]
    if not matches:
        raise KeyError(f"No authored chapter bound to code_pkg={code_pkg!r}")
    return matches


def chapter_by_code_pkg(code_pkg: str, manifest: dict | None = None) -> dict:
    matches = chapters_by_code_pkg(code_pkg, manifest)
    if len(matches) != 1:
        raise ValueError(
            f"Expected unique chapter for code_pkg={code_pkg!r}, found {[c['id'] for c in matches]}"
        )
    return matches[0]


def chapter_file_prefix(entry_or_id: dict | str, manifest: dict | None = None) -> str:
    entry = chapter_by_id(entry_or_id, manifest) if isinstance(entry_or_id, str) else entry_or_id
    fname = str(entry["file"])
    m = CHAPTER_NUM_PREFIX_RE.match(fname)
    if not m:
        raise ValueError(f"Cannot extract numeric file prefix from {fname!r}")
    return m.group(1)


def chapter_section_prefix(entry_or_id: dict | str, manifest: dict | None = None) -> str:
    raw = chapter_file_prefix(entry_or_id, manifest)
    stripped = raw.lstrip("0")
    return stripped if stripped and not stripped[0].isalpha() else f"0{stripped}"


def exercise_chapter_numbers(manifest: dict | None = None) -> list[int]:
    nums: list[int] = []
    for ch in authored_chapters(manifest):
        if ch["id"] in {"overview", "quickstart"}:
            continue
        prefix = chapter_file_prefix(ch)
        if prefix.isdigit():
            nums.append(int(prefix))
    return nums


def manifest_figure_html_ids(manifest: dict | None = None) -> frozenset[str]:
    ids: set[str] = set()
    for fig in authored_figures(manifest):
        fname = Path(str(fig.get("file", ""))).name
        m = re.match(r"^fig0*(\d+[a-z]?)_", fname)
        if not m:
            raise ValueError(f"Cannot derive HTML figure id from manifest figure {fig!r}")
        ids.add(f"fig-{m.group(1)}")
    return frozenset(ids)


def pdf_manifest_digest_bytes(manifest: dict | None = None) -> bytes:
    """Canonical UTF-8 JSON bytes of `book_manifest.json` excluding non-print bindings.

    Strips non-print `code_pkg` bindings. While `v3_architecture.active` is `False`,
    also strips the inactive `v3_architecture` block (and default `pdf_delivery_mode="local"`)
    so existing v2.1.0 PDF `/SourceDigest` checks remain bit-identical until v3 activates.
    """
    data = copy.deepcopy(manifest if manifest is not None else load_manifest())
    chapters = data.get("chapters")
    if isinstance(chapters, list):
        for ch in chapters:
            if isinstance(ch, dict):
                ch.pop("code_pkg", None)
    if not is_v3_active(data):
        data.pop("v3_architecture", None)
        if data.get("pdf_delivery_mode") == DEFAULT_PDF_DELIVERY_MODE:
            data.pop("pdf_delivery_mode", None)
    return json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
