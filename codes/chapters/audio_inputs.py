"""Local audio input provenance and a common, gain-preserving edge taper."""
from __future__ import annotations

import ast
from hashlib import sha256
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]


def generator_inputs(generator: str) -> tuple[Path, ...]:
    """Follow explicit local module imports, including relative core re-exports."""
    pending = [Path(generator).resolve()]
    seen: set[Path] = set()
    while pending:
        path = pending.pop()
        if path in seen:
            continue
        seen.add(path)
        for node in ast.walk(ast.parse(path.read_bytes())):
            if isinstance(node, ast.ImportFrom):
                names = [node.module] if node.module else [alias.name for alias in node.names]
                base = path.parents[node.level - 1] if node.level else _ROOT
            elif isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
                base = _ROOT
            else:
                continue
            for name in names:
                candidate = base.joinpath(*name.split(".")).with_suffix(".py")
                if candidate.is_relative_to(_ROOT / "codes" / "chapters") and candidate.is_file():
                    pending.append(candidate)
    return tuple(sorted(seen))


def input_digests(inputs: tuple[Path, ...]) -> dict[str, str]:
    """Use checkout-independent keys and re-read source bytes at each check."""
    return {p.relative_to(_ROOT).as_posix(): sha256(p.read_bytes()).hexdigest() for p in inputs}


def fade_edges(signal: np.ndarray, sample_rate: int) -> np.ndarray:
    """Taper a mono signal over 20 ms at both ends without peak rescaling."""
    out = np.array(signal, dtype=np.float64, copy=True)
    length = min(round(0.02 * sample_rate), out.size // 2)
    if length:
        ramp = np.sin(np.linspace(0, np.pi / 2, length)) ** 2
        out[:length] *= ramp
        out[-length:] *= ramp[::-1]
    return out
