#!/usr/bin/env python3
"""Recipe Live Mic (<120 LOC): 16 kHz Chunked VAD + Ring-Buffer Streaming Demo.

`--mode dry-run` uses pure stdlib + NumPy on a synthetic 16 kHz stream;
`--mode live` lazily imports optional `sounddevice` for real microphone capture.
"""
from __future__ import annotations

import argparse
import json
import sys
import numpy as np


class RingBufferVAD:
    """Fixed-capacity 16 kHz PCM ring buffer + RMS/ZCR chunked VAD with hangover."""

    def __init__(self, sr: int = 16000, chunk: int = 320, cap_sec: float = 1.0,
                 rms_thresh: float = 0.03, hangover: int = 6) -> None:
        self.sr, self.chunk, self.rms_thresh, self.hangover = sr, chunk, rms_thresh, hangover
        self.buf = np.zeros(int(sr * cap_sec), dtype=np.float32)
        self.write_pos = self.filled = self.peak_fill = self.chunks_seen = self.speech_chunks = 0
        self.in_speech, self.hang_left = False, 0
        self.events: list[dict[str, float | str]] = []

    def push_chunk(self, pcm: np.ndarray) -> bool:
        x = np.asarray(pcm, dtype=np.float32).reshape(-1)
        n, cap = x.size, self.buf.size
        end = self.write_pos + n
        if end <= cap:
            self.buf[self.write_pos:end] = x
        else:
            first = cap - self.write_pos
            self.buf[self.write_pos:] = x[:first]
            self.buf[:n - first] = x[first:]
        self.write_pos = end % cap
        self.filled = min(cap, self.filled + n)
        self.peak_fill = max(self.peak_fill, self.filled)
        t_sec = round((self.chunks_seen * self.chunk) / self.sr, 3)
        self.chunks_seen += 1
        rms = float(np.sqrt(np.mean(x * x) + 1e-12))
        zcr = float(np.mean(x[:-1] * x[1:] < 0.0)) if n > 1 else 0.0
        if (rms >= self.rms_thresh) and (0.005 <= zcr <= 0.35):
            self.hang_left = self.hangover
            if not self.in_speech:
                self.in_speech = True
                self.events.append({"event": "speech_start", "t_sec": t_sec, "rms": round(rms, 4)})
        elif self.in_speech:
            if self.hang_left > 0:
                self.hang_left -= 1
            else:
                self.in_speech = False
                self.events.append({"event": "speech_end", "t_sec": t_sec, "rms": round(rms, 4)})
        if self.in_speech:
            self.speech_chunks += 1
        return self.in_speech


def run_dry_run(sr: int, chunk: int, duration_s: float) -> dict[str, object]:
    vad = RingBufferVAD(sr=sr, chunk=chunk)
    rng = np.random.default_rng(42)
    n_total = int(sr * duration_s)
    t = np.arange(n_total, dtype=np.float32) / sr
    sig = rng.normal(0.0, 0.003, size=n_total).astype(np.float32)
    mask = (t >= 0.40) & (t < 1.20)
    sig[mask] += 0.22 * np.sin(2.0 * np.pi * 220.0 * t[mask]) + 0.08 * np.sin(2.0 * np.pi * 660.0 * t[mask])
    for start in range(0, n_total - chunk + 1, chunk):
        vad.push_chunk(sig[start:start + chunk])
    return {
        "status": "ok", "recipe_id": "live_mic_100loc", "mode": "dry-run",
        "sample_rate": sr, "chunk_samples": chunk, "chunk_ms": round(1000.0 * chunk / sr, 2),
        "chunks_processed": vad.chunks_seen, "speech_chunks": vad.speech_chunks,
        "ring_buffer_capacity_samples": int(vad.buf.size),
        "ring_buffer_peak_fill": vad.peak_fill, "vad_events": vad.events,
    }


def run_live(sr: int, chunk: int, duration_s: float) -> int:
    try:
        import sounddevice as sd  # type: ignore
    except ImportError:
        print(json.dumps({"status": "error", "fail_closed": True,
                          "reason": "Optional `sounddevice` missing (`pip install sounddevice`). Run `--mode dry-run` on CPU."},
                         ensure_ascii=False), file=sys.stderr)
        return 3
    vad = RingBufferVAD(sr=sr, chunk=chunk)
    def _cb(indata: np.ndarray, _frames: int, _time: object, _status: object) -> None:
        vad.push_chunk(indata[:, 0])
    with sd.InputStream(samplerate=sr, channels=1, blocksize=chunk, dtype="float32", callback=_cb):
        sd.sleep(int(duration_s * 1000))
    print(json.dumps({"status": "ok", "mode": "live", "chunks_processed": vad.chunks_seen,
                      "speech_chunks": vad.speech_chunks, "vad_events": vad.events}, ensure_ascii=False))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="100-LOC 16 kHz live mic chunked VAD & ring-buffer demo.")
    p.add_argument("--mode", choices=("dry-run", "live"), default="dry-run")
    p.add_argument("--sr", type=int, default=16000)
    p.add_argument("--chunk", type=int, default=320)
    p.add_argument("--duration", type=float, default=1.8)
    args = p.parse_args(argv)
    if args.mode == "dry-run":
        print(json.dumps(run_dry_run(args.sr, args.chunk, args.duration), ensure_ascii=False, indent=2))
        return 0
    return run_live(args.sr, args.chunk, args.duration)


if __name__ == "__main__":
    raise SystemExit(main())
