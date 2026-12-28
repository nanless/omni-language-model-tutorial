"""Shared fixtures and audio asset resolution for all 5 runnable workshops.

Prioritizes ``assets/audio/v2/`` when present and populated with WAV files,
and transparently falls back to ``assets/audio/real_voice/downloaded/``.
Works cleanly under both ``pytest`` and standard-library ``unittest``.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import types
import wave
from typing import Iterable

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKSHOPS_ROOT = Path(__file__).resolve().parent

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


_WORKSHOP_ALIASES: dict[str, str] = {
    "ws01": "01_voice_agent_duplex",
    "ws02": "02_codec_eval_and_redlines",
    "ws03": "03_omni_sft_data_and_lora",
    "ws04": "04_streaming_edge_and_safety",
    "ws05": "05_thinker_rl_and_safety",
}


def register_workshop_packages() -> None:
    """Expose numeric-prefixed workshop ``src/`` folders as clean Python packages ``ws01``..``ws05``."""
    for alias, folder in _WORKSHOP_ALIASES.items():
        src_dir = WORKSHOPS_ROOT / folder / "src"
        if not src_dir.is_dir():
            continue
        if alias not in sys.modules:
            pkg = types.ModuleType(alias)
            pkg.__path__ = [str(src_dir)]  # type: ignore[attr-defined]
            pkg.__package__ = alias
            pkg.__file__ = str(src_dir / "__init__.py")
            sys.modules[alias] = pkg


register_workshop_packages()


def resolve_audio_root(repo_root: Path | None = None) -> Path:
    """Return the active real-audio directory, preferring ``assets/audio/v2/`` recursively."""
    base = REPO_ROOT if repo_root is None else Path(repo_root)
    v2_dir = base / "assets" / "audio" / "v2"
    if v2_dir.is_dir() and any(v2_dir.rglob("*.wav")):
        return v2_dir
    fallback = base / "assets" / "audio" / "real_voice" / "downloaded"
    if fallback.is_dir() and any(fallback.rglob("*.wav")):
        return fallback
    raise FileNotFoundError(
        f"No real WAV assets found under {v2_dir} or {fallback}."
    )


def resolve_wav(filename: str, repo_root: Path | None = None) -> Path:
    """Resolve a specific WAV file from ``assets/audio/v2/`` (including ``hero/`` and ``scenes/``) first,
    then fall back to ``assets/audio/real_voice/downloaded/``."""
    base = REPO_ROOT if repo_root is None else Path(repo_root)
    v2_dir = base / "assets" / "audio" / "v2"
    downloaded_dir = base / "assets" / "audio" / "real_voice" / "downloaded"

    direct_candidates = [
        v2_dir / filename,
        v2_dir / "hero" / filename,
        v2_dir / "scenes" / filename,
    ]
    for path in direct_candidates:
        if path.is_file():
            return path
    if v2_dir.is_dir():
        for path in sorted(v2_dir.rglob("*.wav")):
            if path.name == filename:
                return path

    fallback_direct = downloaded_dir / filename
    if fallback_direct.is_file():
        return fallback_direct
    if downloaded_dir.is_dir():
        for path in sorted(downloaded_dir.rglob("*.wav")):
            if path.name == filename:
                return path

    searched = [str(p) for p in [*direct_candidates, fallback_direct]]
    raise FileNotFoundError(
        f"WAV asset {filename!r} not found in {searched}"
    )


def list_all_wavs(repo_root: Path | None = None) -> list[Path]:
    """List all sorted WAV paths recursively under the resolved audio root."""
    return sorted(resolve_audio_root(repo_root).rglob("*.wav"))


_V2_SPEECH_PREFIXES: tuple[str, ...] = (
    "hero_zh_",
    "hero_en_",
    "broadcast_sibilant_",
    "emo_same_text_",
    "sarcasm_",
    "estop_urgent_",
    "zh_",
    "en_",
)


def list_speech_wavs(repo_root: Path | None = None) -> list[Path]:
    """List speech-focused WAV clips across Audio Pack v2 and bundled real_voice masters."""
    base = REPO_ROOT if repo_root is None else Path(repo_root)
    by_name: dict[str, Path] = {}

    v2_dir = base / "assets" / "audio" / "v2"
    if v2_dir.is_dir():
        for path in sorted(v2_dir.rglob("*.wav")):
            if path.name.startswith(_V2_SPEECH_PREFIXES):
                by_name.setdefault(path.name, path)

    downloaded_dir = base / "assets" / "audio" / "real_voice" / "downloaded"
    if downloaded_dir.is_dir():
        for path in sorted(downloaded_dir.rglob("*.wav")):
            if path.name.startswith(("zh_", "en_")):
                by_name.setdefault(path.name, path)

    if by_name:
        return [by_name[name] for name in sorted(by_name)]
    return list_all_wavs(repo_root)


def read_wav_raw_int16(wav_path: str | Path) -> tuple[np.ndarray, int]:
    """Read a PCM16 WAV file as raw int16 array (shape (N,) for mono or (N, C) for multi)."""
    with wave.open(str(wav_path), "rb") as reader:
        sample_rate = reader.getframerate()
        n_channels = reader.getnchannels()
        sampwidth = reader.getsampwidth()
        if sampwidth != 2:
            raise ValueError(f"Expected 16-bit PCM WAV, got {sampwidth * 8}-bit: {wav_path}")
        raw = reader.readframes(reader.getnframes())
    pcm = np.frombuffer(raw, dtype=np.int16)
    if n_channels > 1:
        pcm = pcm.reshape(-1, n_channels)
    return pcm, int(sample_rate)


def read_wav_mono(wav_path: str | Path) -> tuple[np.ndarray, int]:
    """Load WAV audio as mono float64 normalized to [-1.0, 1.0]."""
    try:
        import soundfile as sf  # type: ignore[import-not-found]

        data, sample_rate = sf.read(str(wav_path), dtype="float64", always_2d=False)
        arr = np.asarray(data, dtype=np.float64)
        if arr.ndim == 2:
            arr = arr.mean(axis=1)
        return arr, int(sample_rate)
    except ImportError:
        pcm, sample_rate = read_wav_raw_int16(wav_path)
        arr = pcm.astype(np.float64) / 32768.0
        if arr.ndim == 2:
            arr = arr.mean(axis=1)
        return arr, sample_rate


def read_wav_stereo(wav_path: str | Path) -> tuple[np.ndarray, int]:
    """Load stereo WAV audio as float64 array with shape (N, C) in [-1.0, 1.0]."""
    try:
        import soundfile as sf  # type: ignore[import-not-found]

        data, sample_rate = sf.read(str(wav_path), dtype="float64", always_2d=True)
        return np.asarray(data, dtype=np.float64), int(sample_rate)
    except ImportError:
        pcm, sample_rate = read_wav_raw_int16(wav_path)
        arr = pcm.astype(np.float64) / 32768.0
        if arr.ndim == 1:
            arr = arr[:, None]
        return arr, sample_rate


def write_wav_pcm16(wav_path: str | Path, samples: np.ndarray, sample_rate: int) -> Path:
    """Write float array in [-1.0, 1.0] (1D mono or 2D multi-channel) to PCM16 WAV."""
    out = Path(wav_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(samples, dtype=np.float64)
    if arr.ndim == 1:
        n_channels = 1
        pcm16 = np.round(np.clip(arr, -1.0, 1.0) * 32767.0).astype(np.int16)
    elif arr.ndim == 2:
        n_channels = arr.shape[1]
        pcm16 = np.round(np.clip(arr, -1.0, 1.0) * 32767.0).astype(np.int16)
    else:
        raise ValueError(f"Expected 1D or 2D audio array, got shape {arr.shape}")
    with wave.open(str(out), "wb") as writer:
        writer.setnchannels(n_channels)
        writer.setsampwidth(2)
        writer.setframerate(int(sample_rate))
        writer.writeframes(pcm16.tobytes())
    return out


def ensure_workshop_on_path(workshop_dir: Path) -> None:
    """Ensure a workshop root and repository root are importable."""
    for p in (REPO_ROOT, workshop_dir):
        sp = str(p)
        if sp not in sys.path:
            sys.path.insert(0, sp)


def _register_pytest_fixtures() -> None:
    try:
        import pytest  # type: ignore[import-not-found]
    except ImportError:
        return

    @pytest.fixture(scope="session")
    def repo_root() -> Path:
        return REPO_ROOT

    @pytest.fixture(scope="session")
    def audio_root() -> Path:
        return resolve_audio_root(REPO_ROOT)

    @pytest.fixture(scope="session")
    def real_speech_wavs() -> Iterable[Path]:
        return list_speech_wavs(REPO_ROOT)

    globals()["repo_root"] = repo_root
    globals()["audio_root"] = audio_root
    globals()["real_speech_wavs"] = real_speech_wavs


_register_pytest_fixtures()
