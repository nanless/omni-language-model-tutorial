"""File dependencies shared by the web and print editions."""
import json
from pathlib import Path


def _paper_figure_assets(root: Path) -> list[Path]:
    """Include figures/papers/MANIFEST.json and registered paper figures only when non-empty."""
    manifest_path = root / "figures/papers/MANIFEST.json"
    if not manifest_path.is_file():
        return []
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        return []
    entries = data.get("figures")
    if not isinstance(entries, list) or len(entries) == 0:
        return []

    papers_dir = root / "figures/papers"
    seen: set[Path] = set()
    images: list[Path] = []
    for entry in entries:
        raw_path = None
        if isinstance(entry, str):
            raw_path = entry.strip()
        elif isinstance(entry, dict):
            if entry.get("authored") is False or entry.get("enabled") is False:
                continue
            for key in ("path", "local_path", "file", "output", "image"):
                val = entry.get(key)
                if isinstance(val, str) and val.strip():
                    raw_path = val.strip()
                    break
        if not raw_path:
            continue
        rel = Path(raw_path)
        if rel.is_absolute() or ".." in rel.parts:
            raise ValueError(f"Unsafe paper figure path in figures/papers/MANIFEST.json: {raw_path!r}")
        candidate = root / rel if rel.as_posix().startswith("figures/papers/") else papers_dir / rel
        if candidate not in seen:
            seen.add(candidate)
            images.append(candidate)

    ordered_images = sorted(images, key=lambda p: p.relative_to(root).parts)
    return [manifest_path, *ordered_images]


def publication_assets(root: Path, manifest: dict, *, english: bool) -> list[Path]:
    # Both editions publish every authored illustration, using identical basenames.
    directory = root / ("figures_en" if english else "figures")
    figures = [directory / Path(f["file"]).name for f in manifest["figures"] if f.get("authored")]
    svg_dir = directory / "svg"
    svgs = (
        sorted(
            (p for p in svg_dir.glob("*.svg") if p.is_file() and not p.name.startswith(".")),
            key=lambda p: p.name,
        )
        if svg_dir.is_dir()
        else []
    )
    vendor = root / "scripts/vendor/mathjax-3.2.2"
    # Native WindowsPath ordering folds case. Hash the same sequence on all systems.
    files = (p for p in vendor.rglob("*") if p.is_file() and not p.name.startswith("."))
    ordered = sorted(files, key=lambda p: p.relative_to(vendor).parts)
    paper_assets = _paper_figure_assets(root)
    return [root / "scripts/publication_inputs.py", *figures, *svgs, *ordered, *paper_assets]
