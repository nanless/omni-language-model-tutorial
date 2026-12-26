"""Local audio input provenance and a common, gain-preserving edge taper."""
from __future__ import annotations

import ast
from collections.abc import Sequence
from hashlib import sha256
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
_REAL_VOICE_DIR = (_ROOT / "assets" / "audio" / "real_voice").resolve()
_DOWNLOADED_VOICE_DIR = _REAL_VOICE_DIR / "downloaded"


def _resolve_real_voice_candidate(name: str | Path) -> Path | None:
    """Resolve a WAV reference to a real master under assets/audio/real_voice/ if it exists."""
    raw_str = str(name).strip()
    if not raw_str.endswith(".wav"):
        return None
    raw = Path(raw_str)
    candidates = (
        [raw]
        if raw.is_absolute()
        else [_DOWNLOADED_VOICE_DIR / raw, _REAL_VOICE_DIR / raw, _ROOT / raw]
    )
    for cand in candidates:
        if cand.is_file():
            resolved = cand.resolve()
            if resolved.is_relative_to(_REAL_VOICE_DIR):
                return resolved
    return None


def _python_module_inputs(generator: str | Path) -> set[Path]:
    """Follow explicit local module imports under codes/chapters/, including relative re-exports."""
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
    return seen


def discover_real_audio_inputs(
    generator: str | Path,
    extra_audio: Sequence[str | Path] = (),
) -> tuple[Path, ...]:
    """Scan a generator and its local imports for real-voice master WAV dependencies."""
    modules = _python_module_inputs(generator)
    wavs: set[Path] = set()
    for path in modules:
        for node in ast.walk(ast.parse(path.read_bytes())):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                resolved = _resolve_real_voice_candidate(node.value)
                if resolved is not None:
                    wavs.add(resolved)
    for item in extra_audio:
        resolved = _resolve_real_voice_candidate(item)
        if resolved is None:
            raise FileNotFoundError(
                f"Real audio master not found under {_REAL_VOICE_DIR}: {item!r}"
            )
        wavs.add(resolved)
    return tuple(sorted(wavs))


def generator_inputs(
    generator: str | Path,
    extra_audio: Sequence[str | Path] = (),
) -> tuple[Path, ...]:
    """Return local Python module dependencies plus referenced real-voice master WAVs."""
    seen = _python_module_inputs(generator)
    seen.update(discover_real_audio_inputs(generator, extra_audio=extra_audio))
    return tuple(sorted(seen))


def input_digests(inputs: tuple[Path, ...]) -> dict[str, str]:
    """Use checkout-independent keys and re-read source bytes at each check."""
    return dict(
        sorted(
            (p.relative_to(_ROOT).as_posix(), sha256(p.read_bytes()).hexdigest())
            for p in inputs
        )
    )


def fade_edges(signal: np.ndarray, sample_rate: int) -> np.ndarray:
    """Taper a mono signal over 20 ms at both ends without peak rescaling."""
    out = np.array(signal, dtype=np.float64, copy=True)
    length = min(round(0.02 * sample_rate), out.size // 2)
    if length:
        ramp = np.sin(np.linspace(0, np.pi / 2, length)) ** 2
        out[:length] *= ramp
        out[-length:] *= ramp[::-1]
    return out
