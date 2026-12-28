#!/usr/bin/env python3
"""Omni-Mini S05: Safety Guardrails — SARSteer SVD Null-Space, QIM Watermark & min-tDCF."""
from __future__ import annotations

from pathlib import Path
import sys
from typing import Any
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from codes.omni_mini import read_state, read_wav, station_main, try_load_kernel, write_state, write_wav


def run_station(out_dir: str | Path) -> dict[str, Any]:
    out = Path(out_dir)
    kernels = {k: try_load_kernel(k)[1] for k in ("g23", "g37")}
    s01, s04 = read_state(out, "s01_state.json"), read_state(out, "s04_state.json")
    clean, sr = read_wav(out / s01["clean_wav"])
    rng = np.random.default_rng(37)
    H_safe = rng.normal(size=(12, 32))
    _, sv, vt = np.linalg.svd(H_safe, full_matrices=False)
    q_safe = vt[sv > 1e-10 * sv[0]].T
    v_harm = rng.normal(size=32)
    v_perp = v_harm - q_safe @ (q_safe.T @ v_harm)
    v_perp /= np.linalg.norm(v_perp)
    ortho_err, benign_drift = float(np.max(np.abs(q_safe.T @ v_perp))), float(np.max(np.abs(H_safe @ v_perp)))
    bits = np.array([1, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 1, 0, 0, 1, 0], dtype=int)
    spec, bins = np.fft.rfft(clean), np.arange(80, 80 + len(bits) * 4, 4)
    delta = 0.08 * float(np.median(np.abs(spec[bins])) + 1e-6)
    for b_val, k_bin in zip(bits, bins):
        mag = np.abs(spec[k_bin])
        q_idx = np.round((mag - (0.5 * delta if b_val else 0.0)) / delta)
        spec[k_bin] = max(0.0, q_idx * delta + (0.5 * delta if b_val else 0.0)) * np.exp(1j * np.angle(spec[k_bin]))
    write_wav(out / "s05_watermarked.wav", np.clip(np.fft.irfft(spec, n=len(clean)), -0.98, 0.98), sr)
    sp_r = np.abs(np.fft.rfft(read_wav(out / "s05_watermarked.wav")[0])[bins])
    d0 = np.abs(sp_r - np.round(sp_r / delta) * delta)
    d1 = np.abs(sp_r - (np.round((sp_r - 0.5 * delta) / delta) * delta + 0.5 * delta))
    ber = float(np.mean((d1 < d0).astype(int) != bits))
    bf, sp = rng.normal(2.2, 0.5, size=60), rng.normal(-2.0 + 3.0 * ber, 0.6, size=60)
    c1, c2 = 0.95, 0.50
    min_tdcf = round(float(min((c1 * np.mean(bf < th) + c2 * np.mean(sp >= th)) / min(c1, c2) for th in np.unique(np.concatenate([bf, sp])))), 4)
    state = {
        "station": "S05", "upstream_s04_ok": bool(s04["ok"]), "orthogonality_err": ortho_err,
        "benign_drift": benign_drift, "watermark_bits": len(bits), "watermark_ber": ber,
        "min_tdcf": min_tdcf, "watermarked_wav": "s05_watermarked.wav", "kernels_used": kernels,
        "ok": bool(s04["ok"] and ortho_err < 1e-12 and benign_drift < 1e-12 and ber <= 0.05 and min_tdcf <= 0.25),
    }
    write_state(out, "s05_state.json", state)
    return state


if __name__ == "__main__":
    station_main(run_station, "Omni-Mini S05: Safety Guardrails")
