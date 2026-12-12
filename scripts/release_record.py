"""Create and verify an immutable inventory of one staged course bundle.

Keep the record outside the bundle. A successful comparison establishes byte
identity with a known candidate, not the quality or origin of that candidate.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def inventory(directory: Path) -> dict[str, str]:
    if not directory.is_dir() or directory.is_symlink():
        raise ValueError("Expected an existing, real bundle directory")
    result = {}
    for path in sorted(directory.rglob("*"), key=lambda item: item.relative_to(directory).parts):
        if path.is_symlink():
            raise ValueError(f"Untracked link in release: {path}")
        if not path.is_file():
            continue
        with path.open("rb") as src:
            result[path.relative_to(directory).as_posix()] = hashlib.file_digest(src, "sha256").hexdigest()
    if not result:
        raise ValueError("Empty bundle")
    return result


def verify(directory: Path, record: Path) -> None:
    expected = json.loads(record.read_text(encoding="utf-8"))
    if expected.get("schema") != 1 or not isinstance(expected.get("sha256"), dict):
        raise ValueError("Unknown release record format")
    files = expected["sha256"]
    found = inventory(directory)
    diffs = sorted(k for k in files.keys() | found.keys() if files.get(k) != found.get(k))
    if diffs:
        raise ValueError(f"Bundle differs in {len(diffs)} file(s): {diffs[:10]}")


def record(directory: Path, dest: Path) -> None:
    if dest.resolve().is_relative_to(directory.resolve()):
        raise ValueError("Store the release record outside the bundle")
    git = ["git", "-C", str(ROOT)]
    revision = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    dirty = bool(subprocess.check_output([*git, "status", "--porcelain", "--untracked-files=no"]))
    files = inventory(directory)
    manifest = json.loads((directory / "scripts/book_manifest.json").read_text(encoding="utf-8"))
    for lang in ("zh", "en"):
        for required in ("dist/" + manifest["pdf_filename_" + lang],
                         ("site" if lang == "zh" else "site_en") + "/index.html"):
            if required not in files:
                raise ValueError(f"Missing course asset: {required}")
    payload = {
        "schema": 1,
        "revision": revision,
        "tracked_changes": dirty,
        "python": sys.version.split()[0],
        "host": platform.system(),
        "sha256": files,
    }
    with dest.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("record", type=Path)
    parser.add_argument("--create", action="store_true", help="Create once and immediately compare")
    args = parser.parse_args()
    if args.create:
        record(args.directory, args.record)
    verify(args.directory, args.record)
    print("Exact file set and SHA-256 match:", args.record)


if __name__ == "__main__":
    main()
