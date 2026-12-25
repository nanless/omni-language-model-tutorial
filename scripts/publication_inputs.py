"""File dependencies shared by the web and print editions."""
from pathlib import Path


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
    return [root / "scripts/publication_inputs.py", *figures, *svgs, *ordered]
