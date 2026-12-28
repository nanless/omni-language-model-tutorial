#!/usr/bin/env python3
"""Omni-Mini S03: Full-Duplex Barge-In (900 ms) — NLMS AEC, VAP, Played-ms & DeltaNet Rollback."""
from __future__ import annotations

from pathlib import Path
import sys
from typing import Any
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from codes.omni_mini import read_state, read_wav, station_main, try_load_kernel, write_state, write_wav


def run_station(out_dir: str | Path, barge_in_ms: float = 900.0) -> dict[str, Any]:
    out = Path(out_dir)
    kernels = {k: try_load_kernel(k)[1] for k in ("g26", "g27", "g28", "g29", "g31")}
    s01, s02 = read_state(out, "s01_state.json"), read_state(out, "s02_state.json")
    clean, sr = read_wav(out / s01["clean_wav"])
    n = int(1.6 * sr)
    t = np.arange(n, dtype=np.float64) / sr
    far = 0.25 * np.sin(2.0 * np.pi * 310.0 * t) + 0.15 * np.sin(2.0 * np.pi * 780.0 * t)
    h_true = np.array([0.45, -0.22, 0.11, -0.05, 0.03, -0.015, 0.008, -0.004])
    echo = np.convolve(far, h_true)[:n]
    b_idx = int(round(barge_in_ms * sr / 1000.0))
    usr = np.zeros(n)
    usr[b_idx : b_idx + min(len(clean), n - b_idx)] = 0.85 * clean[: min(len(clean), n - b_idx)]
    mic = echo + usr
    w, L, err = np.zeros(len(h_true)), len(h_true), np.zeros(b_idx)
    for k in range(L, b_idx):
        xv = far[k : k - L : -1]
        err[k] = mic[k] - float(np.dot(w, xv))
        w += 0.45 * err[k] * xv / (float(np.dot(xv, xv)) + 1e-6)
    erle_db = round(float(10.0 * np.log10((np.mean(echo[b_idx // 2 : b_idx] ** 2) + 1e-12) / (np.mean(err[b_idx // 2 : b_idx] ** 2) + 1e-12))), 2)
    vap_p_shift = round(float(1.0 / (1.0 + np.exp(-6.0 * (np.sqrt(np.mean(usr[b_idx : b_idx + 1600] ** 2)) / 0.04 - 0.5)))), 4)
    committed = "".join(a["word"] for a in s02["word_alignments"] if a["end_ms"] <= barge_in_ms)
    dropped = "".join(a["word"] for a in s02["word_alignments"] if a["end_ms"] > barge_in_ms)
    rng = np.random.default_rng(31)
    ks = [v / (np.linalg.norm(v) + 1e-9) for v in rng.normal(size=(12, 4))]
    vs = rng.normal(size=(12, 4))
    S, snap = np.zeros((4, 4)), None
    for step in range(12):
        S = S + np.outer(vs[step] - S @ ks[step], ks[step])
        if step == 2:
            snap = S.copy()
    S_rb = snap.copy()
    for step in range(3, 8):
        S_rb = S_rb + np.outer(vs[step] - S_rb @ ks[step], ks[step])
    S_ref = np.zeros((4, 4))
    for step in range(8):
        S_ref = S_ref + np.outer(vs[step] - S_ref @ ks[step], ks[step])
    rollback_err = float(np.max(np.abs(S_rb - S_ref)))
    write_wav(out / "s03_duplex_stereo.wav", np.stack([far, np.clip(mic, -0.95, 0.95)], axis=1), sr)
    state = {
        "station": "S03", "barge_in_ms": barge_in_ms, "played_ms": barge_in_ms, "erle_db": erle_db,
        "vap_p_shift": vap_p_shift, "committed_text": committed, "dropped_text": dropped,
        "rollback_l_inf_err": rollback_err, "duplex_wav": "s03_duplex_stereo.wav", "kernels_used": kernels,
        "ok": bool(erle_db >= 10.0 and vap_p_shift >= 0.5 and rollback_err < 1e-12 and bool(committed)),
    }
    write_state(out, "s03_state.json", state)
    return state


if __name__ == "__main__":
    station_main(run_station, "Omni-Mini S03: Duplex & Rollback")
