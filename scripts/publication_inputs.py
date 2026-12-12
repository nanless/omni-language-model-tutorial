"""File dependencies shared by the web and print editions."""
from pathlib import Path


def publication_assets(root: Path, manifest: dict, *, english: bool) -> list[Path]:
    # Both editions publish every authored illustration, using identical basenames.
    directory = root / ("figures_en" if english else "figures")
    figures = [directory / Path(f["file"]).name for f in manifest["figures"] if f.get("authored")]
    vendor = root / "scripts/vendor/mathjax-3.2.2"
    return [root / "scripts/publication_inputs.py", *figures,
            *sorted(p for p in vendor.rglob("*") if p.is_file() and not p.name.startswith("."))]
