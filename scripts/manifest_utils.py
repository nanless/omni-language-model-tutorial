"""Shared loader for scripts/book_manifest.json (Single Source of Truth)."""
from __future__ import annotations

from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from codes.chapters.ch00.io_contracts import strict_json_loads

MANIFEST_PATH = ROOT / "scripts" / "book_manifest.json"

DEFAULT_QUALITY_FLOORS: dict[str, int] = {
    "min_chapters": 25,
    "min_research_handbooks": 8,
    "min_browser_labs": 6,
    "min_figures": 156,
    "min_quant_reports": 90,
    "min_exercises": 330,
    "min_equations": 520,
    "min_audio_wavs": 112,
    "min_site_audio_players": 145,
    "min_language_bar_docs": 80,
    "min_lockfile_pinned": 251,
}


def load_manifest() -> dict:
    return strict_json_loads(MANIFEST_PATH.read_bytes())


def quality_floors(manifest: dict | None = None) -> dict[str, int]:
    data = manifest or load_manifest()
    raw = data.get("quality_floors")
    merged = dict(DEFAULT_QUALITY_FLOORS)
    if isinstance(raw, dict):
        for key, value in raw.items():
            if isinstance(value, int):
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


def authored_figures(manifest: dict | None = None) -> list[dict]:
    data = manifest or load_manifest()
    return [fig for fig in data["figures"] if fig.get("authored")]


def manifest_figure_html_ids(manifest: dict | None = None) -> frozenset[str]:
    ids: set[str] = set()
    for fig in authored_figures(manifest):
        fname = Path(str(fig.get("file", ""))).name
        m = re.match(r"^fig0*(\d+[a-z]?)_", fname)
        if not m:
            raise ValueError(f"Cannot derive HTML figure id from manifest figure {fig!r}")
        ids.add(f"fig-{m.group(1)}")
    return frozenset(ids)
