#!/usr/bin/env python3
"""Omni-Mini S01: Listen Clear — SRO 62.5 ppm compensation + WOLA Wiener denoise."""
from __future__ import annotations

from pathlib import Path
import sys
from typing import Any
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from codes.omni_mini import (
    estimate_sro_ppm, load_hero_cafe_mix, station_main, try_load_kernel, write_state, write_wav,
)


def _wola_denoise(x: np.ndarray, n_fft: int = 512, hop: int = 256) -> tuple[np.ndarray, float]:
    win, xp = np.sqrt(np.hanning(n_fft) + 1e-12), np.pad(x, (n_fft, n_fft))
    specs = np.stack([np.fft.rfft(xp[s : s + n_fft] * win) for s in range(0, len(xp) - n_fft + 1, hop)])
    noise_psd = np.percentile(np.abs(specs) ** 2, 15, axis=0)
    gain = np.maximum(0.18, 1.0 - 0.75 * noise_psd / (np.abs(specs) ** 2 + 1e-12))
    out, ref, norm = np.zeros(len(xp)), np.zeros(len(xp)), np.zeros(len(xp))
    for i, s in enumerate(range(0, len(xp) - n_fft + 1, hop)):
        out[s : s + n_fft] += np.fft.irfft(specs[i] * gain[i], n=n_fft) * win
        ref[s : s + n_fft] += np.fft.irfft(specs[i], n=n_fft) * win
        norm[s : s + n_fft] += win**2
    sl = slice(n_fft, n_fft + len(x))
    return np.clip((out / np.maximum(norm, 1e-9))[sl], -0.98, 0.98), float(np.max(np.abs((ref / np.maximum(norm, 1e-9))[sl] - x)))


def run_station(out_dir: str | Path, sro_ppm: float = 62.5) -> dict[str, Any]:
    out = Path(out_dir)
    kernels = {k: try_load_kernel(k)[1] for k in ("g01", "g02", "g03", "g06", "g07")}
    raw, sr, src = load_hero_cafe_mix(max_sec=2.0)
    idx = np.arange(len(raw), dtype=np.float64)
    drifted = np.interp(idx * (1.0 + sro_ppm * 1e-6), idx, raw)
    est_ppm = estimate_sro_ppm(raw, drifted, sr)
    corrected = np.interp(idx / (1.0 + est_ppm * 1e-6), idx, drifted)
    clean, wola_err = _wola_denoise(corrected)
    snr_gain_db = round(float(20.0 * np.log10((np.percentile(np.abs(corrected), 20) + 1e-9) / (np.percentile(np.abs(clean), 20) + 1e-9))), 2)
    residual_ppm = round(abs(sro_ppm - est_ppm), 3)
    write_wav(out / "s01_clean.wav", clean, sr)
    state = {
        "station": "S01", "source_wav": src, "sample_rate": sr, "duration_s": round(len(clean) / sr, 3),
        "injected_sro_ppm": sro_ppm, "estimated_sro_ppm": round(est_ppm, 3), "residual_sro_ppm": residual_ppm,
        "wola_recon_err": wola_err, "snr_gain_db": snr_gain_db, "clean_wav": "s01_clean.wav",
        "kernels_used": kernels, "ok": bool(wola_err < 1e-6 and residual_ppm <= 5.0 and snr_gain_db > 0.0),
    }
    write_state(out, "s01_state.json", state)
    return state


if __name__ == "__main__":
    station_main(run_station, "Omni-Mini S01: Listen Clear")
