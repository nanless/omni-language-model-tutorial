"""Shared loader for scripts/book_manifest.json (Single Source of Truth)."""
from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from codes.chapters.ch00.io_contracts import strict_json_loads

MANIFEST_PATH = ROOT / "scripts" / "book_manifest.json"


def load_manifest() -> dict:
    return strict_json_loads(MANIFEST_PATH.read_bytes())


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
