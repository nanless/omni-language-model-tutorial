"""Discover local Python inputs of the per-chart functions without importing them."""
from __future__ import annotations

import ast
from functools import lru_cache
from pathlib import Path
import re


def _modules(node: ast.AST, owner: Path):
    for item in ast.walk(node):
        if isinstance(item, ast.ImportFrom):
            if item.level:
                prefix = owner.parts[:-item.level]
            else:
                prefix = ()
            module = (*prefix, *(item.module or "").split("."))
            if module[:2] == ("codes", "chapters"):
                yield Path(*module).with_suffix(".py")
        if isinstance(item, ast.Import):
            for name in item.names:
                if name.name.startswith("codes.chapters."):
                    yield Path(*name.name.split(".")).with_suffix(".py")


@lru_cache(maxsize=8)
def dependency_map(root: Path) -> dict[str, tuple[str, ...]]:
    """Hash imported facades and their implementations, including relative imports."""
    path = Path("scripts/make_quant_part2.py")
    tree = ast.parse((root / path).read_text(encoding="utf-8"))
    dependencies = {}

    @lru_cache(maxsize=None)
    def imports(module):
        node = ast.parse((root / module).read_text(encoding="utf-8"))
        return set(_modules(node, module))

    for fn in tree.body:
        if not isinstance(fn, ast.FunctionDef):
            continue
        name = re.match(r"make_(fig\d+[a-z]?)_", fn.name)
        if not name:
            continue
        pending = set(_modules(fn, path))
        found = set()
        while pending:
            module = pending.pop()
            if module in found or not (root / module).is_file():
                continue
            found.add(module)
            pending.update(imports(module) - found)
        found.add(Path("scripts/figure_dependencies.py"))
        dependencies[name[1]] = tuple(sorted(f.as_posix() for f in found))
    return dependencies


def chart_inputs(root: Path, name: str) -> tuple[str, ...]:
    key = name.split("_", 1)[0]
    return dependency_map(root)[key]

