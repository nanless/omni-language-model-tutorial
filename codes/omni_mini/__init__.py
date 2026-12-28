"""Stateful 6-station zero-GPU Omni-Mini pipeline (S01..S06, pure stdlib + NumPy)."""
from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
import sys
import tempfile
import wave
from typing import Any, Callable

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

SR = 16000
STATIONS: tuple[tuple[str, str], ...] = (
    ("S01", "s01_listen_clear"),
    ("S02", "s02_understand_and_zoom"),
    ("S03", "s03_duplex_and_rollback"),
    ("S04", "s04_train_without_blindness"),
    ("S05", "s05_safety_guardrails"),
    ("S06", "s06_eval_graduation_gate"),
)


def try_load_kernel(prefix: str) -> tuple[Any | None, str]:
    """Import ``codes.kernels.{prefix}_*`` when available; otherwise return fallback tag."""
    kdir = REPO_ROOT / "codes" / "kernels"
    if kdir.is_dir():
        for path in sorted(kdir.glob(f"{prefix.lower()}*.py")):
            if path.name.startswith("_"):
                continue
            mod_name = f"codes.kernels.{path.stem}"
            try:
                return importlib.import_module(mod_name), mod_name
            except Exception:
                continue
    return None, "fallback"


def read_wav(path: str | Path) -> tuple[np.ndarray, int]:
    """Read PCM16 WAV as float64 in [-1, 1] (1D mono or 2D multi-channel)."""
    with wave.open(str(path), "rb") as wf:
        sr, ch, sw = wf.getframerate(), wf.getnchannels(), wf.getsampwidth()
        if sw != 2:
            raise ValueError(f"Expected 16-bit PCM WAV, got {sw * 8}-bit: {path}")
        pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
    arr = pcm.astype(np.float64) / 32768.0
    return (arr.reshape(-1, ch) if ch > 1 else arr), int(sr)


def write_wav(path: str | Path, samples: np.ndarray, sr: int = SR) -> Path:
    """Write 1D mono or 2D stereo float array to 16-bit PCM WAV."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(samples, dtype=np.float64)
    ch = 1 if arr.ndim == 1 else int(arr.shape[1])
    pcm = np.round(np.clip(arr, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(out), "wb") as wf:
        wf.setnchannels(ch)
        wf.setsampwidth(2)
        wf.setframerate(int(sr))
        wf.writeframes(pcm.tobytes())
    return out


def load_hero_cafe_mix(max_sec: float = 2.0) -> tuple[np.ndarray, int, str]:
    """Load bundled hero_cafe_mix_snr5db.wav with deterministic synthetic fallback."""
    candidates = (
        REPO_ROOT / "assets" / "audio" / "v2" / "hero" / "hero_cafe_mix_snr5db.wav",
        REPO_ROOT / "assets" / "audio" / "real_voice" / "downloaded" / "zh_female_clean.wav",
    )
    for wav_path in candidates:
        if wav_path.is_file():
            x, sr = read_wav(wav_path)
            if x.ndim == 2:
                x = x.mean(axis=1)
            n_max = int(round(max_sec * sr))
            return x[:n_max], sr, str(wav_path.relative_to(REPO_ROOT).as_posix())
    n = int(round(max_sec * SR))
    t = np.arange(n, dtype=np.float64) / SR
    rng = np.random.default_rng(20261228)
    env = 0.5 * (1.0 + np.sin(2.0 * np.pi * 2.5 * t))
    speech = env * (0.45 * np.sin(2.0 * np.pi * 220.0 * t) + 0.25 * np.sin(2.0 * np.pi * 660.0 * t))
    noise = rng.normal(0.0, 0.08, size=n)
    return np.clip(speech + noise, -0.95, 0.95), SR, "builtin_noisy_speech_fallback"


def estimate_sro_ppm(ref: np.ndarray, drifted: np.ndarray, sr: int) -> float:
    """Sub-sample SRO estimator via Hann-windowed 32x zero-padded cross-correlation slope."""
    win_n = sr // 4
    nfft = 1 << int(np.ceil(np.log2(win_n * 2)))
    os_factor, max_lag = 32, 16
    hann = np.hanning(win_n)
    offsets = np.linspace(sr // 10, len(ref) - win_n - sr // 10, 5, dtype=int)
    centers, lags = [], []
    for off in offsets:
        a = (ref[off : off + win_n] - np.mean(ref[off : off + win_n])) * hann
        b = (drifted[off : off + win_n] - np.mean(drifted[off : off + win_n])) * hann
        spec = np.fft.rfft(b, n=nfft) * np.conj(np.fft.rfft(a, n=nfft))
        big = np.zeros((nfft * os_factor) // 2 + 1, dtype=np.complex128)
        big[: len(spec)] = spec
        xc = np.fft.irfft(big, n=nfft * os_factor)
        span = max_lag * os_factor
        window = np.concatenate([xc[-span:], xc[: span + 1]])
        idx = int(np.argmax(window)) - span
        centers.append(float(off + win_n // 2))
        lags.append(float(idx) / float(os_factor))
    slope = float(np.polyfit(np.asarray(centers), np.asarray(lags), 1)[0])
    return -1e6 * slope


def station_main(run_fn: Callable[[Path], dict[str, Any]], desc: str, *, exit_on_fail: bool = False) -> None:
    """Uniform CLI entrypoint for individual Omni-Mini station scripts."""
    ap = argparse.ArgumentParser(description=desc)
    ap.add_argument("--out", default=str(Path(tempfile.gettempdir()) / "omni_mini_run"))
    res = run_fn(Path(ap.parse_args().out))
    print(json.dumps(res, indent=2, ensure_ascii=False))
    if exit_on_fail and not res.get("passed", res.get("ok", False)):
        raise SystemExit(1)


def read_state(out_dir: str | Path, filename: str) -> dict[str, Any]:
    return json.loads((Path(out_dir) / filename).read_text(encoding="utf-8"))


def write_state(out_dir: str | Path, filename: str, payload: dict[str, Any]) -> Path:
    path = Path(out_dir) / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def parse_station_selection(station_spec: str | None) -> list[str]:
    """Parse None, 'S03', 'S01..S04', or 'S01,S02' into ordered station IDs."""
    valid = [sid for sid, _ in STATIONS]
    if not station_spec:
        return valid
    spec = station_spec.strip().upper()
    if ".." in spec:
        lo, hi = [p.strip() for p in spec.split("..", 1)]
        if lo not in valid or hi not in valid:
            raise ValueError(f"Unknown station range: {station_spec!r}")
        i0, i1 = valid.index(lo), valid.index(hi)
        if i0 > i1:
            raise ValueError(f"Reversed station range: {station_spec!r}")
        return valid[i0 : i1 + 1]
    parts = [p.strip() for p in spec.split(",") if p.strip()]
    for p in parts:
        if p not in valid:
            raise ValueError(f"Unknown station ID: {p!r} (expected one of {valid})")
    return [sid for sid in valid if sid in parts]


def run_journey(out_dir: str | Path, station_spec: str | None = None) -> dict[str, Any]:
    """Execute selected (or all 6) Omni-Mini stations in sequence under ``out_dir``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    selected = parse_station_selection(station_spec)
    # Auto-run prerequisite stations if their state JSON is absent in out_dir
    valid_ids = [sid for sid, _ in STATIONS]
    max_idx = max(valid_ids.index(s) for s in selected)
    state_files = {
        "S01": "s01_state.json",
        "S02": "s02_state.json",
        "S03": "s03_state.json",
        "S04": "s04_state.json",
        "S05": "s05_state.json",
        "S06": "omni_mini_graduation_report.json",
    }
    to_run: list[tuple[str, str]] = []
    for sid, mod_stem in STATIONS[: max_idx + 1]:
        if sid in selected or not (out / state_files[sid]).is_file():
            to_run.append((sid, mod_stem))

    results: list[dict[str, Any]] = []
    all_ok = True
    for sid, mod_stem in to_run:
        mod = importlib.import_module(f"codes.omni_mini.{mod_stem}")
        res = mod.run_station(out)
        ok = bool(res.get("passed", res.get("ok", False)))
        all_ok = all_ok and ok
        results.append({"station": sid, "module": mod_stem, "ok": ok, "summary": res})

    grad_path = out / "omni_mini_graduation_report.json"
    grad = json.loads(grad_path.read_text(encoding="utf-8")) if grad_path.is_file() else None
    return {
        "ok": all_ok,
        "passed": bool(grad["passed"]) if grad is not None else all_ok,
        "out_dir": str(out),
        "requested_stations": selected,
        "executed_stations": [r["station"] for r in results],
        "results": results,
        "graduation_report": grad,
    }
