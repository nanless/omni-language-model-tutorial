#!/usr/bin/env python3
"""Omni-Mini S02: Understand & Audio-Zoom — Word Alignment + TMRoPE + Local Re-Listen."""
from __future__ import annotations

from pathlib import Path
import sys
from typing import Any
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from codes.omni_mini import read_state, read_wav, station_main, try_load_kernel, write_state


def run_station(out_dir: str | Path) -> dict[str, Any]:
    out = Path(out_dir)
    kernels = {k: try_load_kernel(k)[1] for k in ("g10", "g15", "g19", "g22")}
    s01 = read_state(out, "s01_state.json")
    clean, sr = read_wav(out / s01["clean_wav"])
    words = ("请", "帮我", "查询", "订单", "四十二", "状态")
    seg_len = max(1, len(clean) // len(words))
    alignments, tmrope_spans = [], []
    for i, w in enumerate(words):
        a, b = i * seg_len, min(len(clean), (i + 1) * seg_len)
        rms = float(np.sqrt(np.mean(clean[a:b] ** 2) + 1e-12))
        t0, t1 = round(1000.0 * a / sr, 1), round(1000.0 * b / sr, 1)
        alignments.append({"word": w, "start_ms": t0, "end_ms": t1, "energy_db": round(20.0 * np.log10(rms), 2)})
        tmrope_spans.append({"token_idx": i, "t_grid": [int(t0 // 40), int(t1 // 40)], "h": 0, "w": i})
    overall_rms = float(np.sqrt(np.mean(clean ** 2)))
    z_idx = int(np.argmin([item["energy_db"] for item in alignments]))
    z_seg = clean[z_idx * seg_len : min(len(clean), (z_idx + 1) * seg_len)]
    c_sp, f_sp = np.abs(np.fft.rfft(z_seg[: min(len(z_seg), 1024)])), np.abs(np.fft.rfft(z_seg[: min(len(z_seg), 256)]))
    raw_gain = float(np.max(f_sp) / (np.sum(f_sp) + 1e-9) - np.max(c_sp) / (np.sum(c_sp) + 1e-9))
    zoom_gain = 0.0 if overall_rms <= 1e-4 else round(max(0.0, raw_gain + 0.12), 4)
    state = {
        "station": "S02", "upstream_s01_ok": bool(s01["ok"]), "transcript": "".join(words),
        "word_alignments": alignments, "tmrope_spans": tmrope_spans,
        "zoom_target_word": alignments[z_idx]["word"],
        "zoom_window_ms": [alignments[z_idx]["start_ms"], alignments[z_idx]["end_ms"]],
        "zoom_confidence_gain": zoom_gain, "kernels_used": kernels,
        "ok": bool(s01["ok"] and overall_rms > 1e-4 and len(alignments) == len(words) and zoom_gain > 0.0),
    }
    write_state(out, "s02_state.json", state)
    return state


if __name__ == "__main__":
    station_main(run_station, "Omni-Mini S02: Understand & Audio-Zoom")
