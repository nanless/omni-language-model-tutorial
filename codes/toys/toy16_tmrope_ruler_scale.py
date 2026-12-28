#!/usr/bin/env python3
"""Toy 16: 3D TMRoPE ruler scale (6.4s mm-ruler vs 112.52h km-ruler) & turn collision (<=118 lines)."""
from __future__ import annotations
import argparse, sys, tempfile, wave
from pathlib import Path
import numpy as np

SR, BREAK_MODES = 16000, ("turn_collision", "wrong_base")


def load_audio(in_wav: str | None) -> tuple[np.ndarray, str]:
    root = Path(__file__).resolve().parents[2]
    for p in ([Path(in_wav)] if in_wav else []) + [root / "assets/audio/v2/scenes/av_sync_0ms.wav", root / "assets/audio/v2/hero/hero_zh_cafe_clean_3200ms.wav"]:
        if p.is_file():
            with wave.open(str(p), "rb") as wf:
                sr_in, ch = wf.getframerate(), wf.getnchannels()
                x = np.frombuffer(wf.readframes(wf.getnframes()), np.int16).astype(np.float64) / 32768.0
            x = x.reshape(-1, ch).mean(axis=1) if ch > 1 else x
            if sr_in != SR:
                x = np.interp(np.linspace(0, 1, int(round(len(x) * SR / sr_in)), endpoint=False), np.linspace(0, 1, len(x), endpoint=False), x)
            return x[: int(3.0 * SR)], p.name
    t = np.arange(int(2.4 * SR)) / SR
    return 0.42 * np.sin(2 * np.pi * 240 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 2.0 * t)), "builtin_sync"


def save_group(out_dir: Path, tracks: dict[str, np.ndarray]) -> float:
    out_dir.mkdir(parents=True, exist_ok=True)
    fade, faded = int(0.015 * SR), {}
    for k, v in tracks.items():
        y, n = np.array(v, dtype=np.float64, copy=True), min(fade, len(v) // 2)
        if n > 0: r = np.sin(np.linspace(0.0, np.pi / 2.0, n)) ** 2; y[:n] *= r; y[-n:] *= r[::-1]
        faded[k] = y
    g = min((10.0 ** (-18.0 / 20.0)) / max(float(np.sqrt(np.mean(faded["02_ch63_km_ruler_112h"] ** 2))), 1e-9), 0.94 / max(max(float(np.max(np.abs(v))) for v in faded.values()), 1e-9))
    for name, y in faded.items():
        pcm = np.clip(np.round(y * g * 32767.0), -32767, 32767).astype(np.int16)
        with wave.open(str(out_dir / f"{name}.wav"), "wb") as wf:
            wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(SR); wf.writeframes(pcm.tobytes())
    return g


def rope_freqs(d_h: int = 128, base: float = 1e6) -> np.ndarray:
    return base ** (-2.0 * np.arange(d_h // 2, dtype=np.float64) / d_h)


def rope_matrix(pos: float, freqs: np.ndarray) -> np.ndarray:
    d_h = 2 * len(freqs); r = np.zeros((d_h, d_h), dtype=np.float64)
    c, s = np.cos(pos * freqs), np.sin(pos * freqs)
    for j in range(len(freqs)):
        r[2 * j, 2 * j] = c[j]; r[2 * j, 2 * j + 1] = -s[j]
        r[2 * j + 1, 2 * j] = s[j]; r[2 * j + 1, 2 * j + 1] = c[j]
    return r


def ruler_periods(base: float = 1e6, dt_40ms: float = 0.04, d_h: int = 128) -> dict[str, float]:
    w = rope_freqs(d_h, base)
    # 12.5 Hz audio token step = 2 * 40ms = 0.08s; 13 tok/s mixed text+audio stream = 1/13 s
    t_ch15_s = float((2.0 * np.pi / w[15]) * dt_40ms)
    t_ch63_h = float((2.0 * np.pi / w[-1]) * (2.0 * dt_40ms) / 3600.0)
    t_ch63_13_h = float((2.0 * np.pi / w[-1]) / 13.0 / 3600.0)
    return {"ch0_s": float((2.0 * np.pi / w[0]) * dt_40ms), "ch15_s": t_ch15_s, "ch63_12p5hz_h": t_ch63_h, "ch63_13hz_h": t_ch63_13_h}


def verify() -> int:
    w = rope_freqs(128, 1e6); per = ruler_periods(1e6, 0.04, 128); per_bad = ruler_periods(1e4, 0.04, 128)
    rm, rn, rdiff = rope_matrix(17.0, w), rope_matrix(53.0, w), rope_matrix(36.0, w)
    ortho_err = float(np.max(np.abs(rm.T @ rm - np.eye(128))))
    rng = np.random.default_rng(16); q, k = rng.normal(size=128), rng.normal(size=128)
    rel_err = abs(float((rm @ q) @ (rn @ k)) - float(q @ (rdiff @ k)))
    ok = (abs(per["ch63_12p5hz_h"] - 112.52) < 0.01 and abs(per["ch63_13hz_h"] - 108.19) < 0.01
          and abs(per["ch15_s"] - 6.40) < 0.01 and per_bad["ch63_12p5hz_h"] < 2.0
          and ortho_err < 1e-12 and rel_err < 1e-12)
    print(f"[{'VERIFY PASS' if ok else 'VERIFY FAIL'}] Toy 16: ch15={per['ch15_s']:.2f}s, ch63={per['ch63_12p5hz_h']:.2f}h (13/s={per['ch63_13hz_h']:.2f}h), ortho={ortho_err:.2e}, rel={rel_err:.2e}")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Toy 16: TMRoPE ruler scale (6.4s vs 112.52h) & multi-turn collision.")
    ap.add_argument("--in", dest="in_wav", default=None); ap.add_argument("--out", default=str(Path(tempfile.gettempdir()) / "omni_toys" / "toy16"))
    ap.add_argument("--student", action="store_true", help="Print student practice hint for Ch06 3D TMRoPE.")
    ap.add_argument("--break", dest="break_mode", nargs="?", const="turn_collision", default=None, help=f"Break mode {BREAK_MODES}.")
    ap.add_argument("--verify", action="store_true", help="Run non-circular mathematical/physical self-verification.")
    args = ap.parse_args()
    if args.verify: return verify()
    if args.break_mode and args.break_mode not in BREAK_MODES and args.break_mode != "default":
        print(f"[ERROR] Unknown --break {args.break_mode!r}; expected one of {BREAK_MODES}", file=sys.stderr); return 2
    x, src = load_audio(args.in_wav); t = np.arange(len(x)) / SR
    per, per_bad = ruler_periods(1e6, 0.04, 128), ruler_periods(1e4, 0.04, 128)
    # Audible scale cues: ch0 fast mm-ruler (4Hz tick), ch63 slow km-ruler (clean steady carrier), turn collision (overlapping ghost)
    mm_ruler = 0.72 * x + 0.14 * np.sin(2 * np.pi * 880 * t) * (np.sin(2 * np.pi * 4.0 * t) > 0.85)
    km_ruler = x.copy()
    shift = int(0.32 * SR); collision = 0.62 * x + 0.52 * np.roll(x, shift)
    tracks = {"01_ch0_mm_ruler_6p4s": mm_ruler, "02_ch63_km_ruler_112h": km_ruler, "03_collapse_turn_collision": collision}
    gain = save_group(Path(args.out), tracks)
    print(f"=== Toy 16: TMRoPE 标尺尺度 (6.40s 毫米尺 vs 112.52h 公里尺) 与跨轮碰撞 (src={src}, gain={20*np.log10(gain):+.1f} dB) ===")
    if args.break_mode:
        bm = "turn_collision" if args.break_mode == "default" else args.break_mode
        print(f"  [BREAK MODE: {bm}] B=1e4 最高通道崩缩至 {per_bad['ch63_12p5hz_h']:.2f}h；连续[16,24,24]时间上限仅 {per['ch15_s']:.2f}s 致轮次相位碰撞")
    print(f"  连续时间块 ch0..15 | ch0={per['ch0_s']:.3f}s, ch15={per['ch15_s']:.2f}s [YELLOW 毫米尺上限]")
    print(f"  交错全通道 ch63    | B=1e6: 12.5Hz={per['ch63_12p5hz_h']:.2f}h / 13/s={per['ch63_13hz_h']:.2f}h [GREEN 公里尺] | B=1e4仅 {per_bad['ch63_12p5hz_h']:.2f}h [RED]")
    if args.student:
        print("  [STUDENT HINT] 对接 Ch06 3D TMRoPE：运行 python3 scripts/omni_lab.py check E06-10 校验三轴相对位移不变性。")
    print(f"  WAV输出: {args.out} (共 {len(tracks)} 段，-18 dBFS 共享增益)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
