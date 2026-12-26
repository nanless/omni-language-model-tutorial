#!/usr/bin/env python3
"""Toy 06: Multi-stream Delay Pattern ghost desync vs causal staircase alignment (<=120 lines)."""
from __future__ import annotations
import argparse, importlib, sys, tempfile, wave
from pathlib import Path
import numpy as np

SR, BANDS = 16000, [(0, 700), (700, 1800), (1800, 3600), (3600, 8000)]


def load_audio(in_wav: str | None) -> tuple[np.ndarray, str]:
    root = Path(__file__).resolve().parents[2]
    cands = ([Path(in_wav)] if in_wav else []) + [
        root / "assets/audio/v2/hero/hero_zh_cafe_clean_3200ms.wav",
        root / "assets/audio/real_voice/downloaded/zh_female_clean.wav",
    ]
    for p in cands:
        if p.is_file():
            with wave.open(str(p), "rb") as wf:
                sr_in, ch = wf.getframerate(), wf.getnchannels()
                x = np.frombuffer(wf.readframes(wf.getnframes()), np.int16).astype(np.float64) / 32768.0
            x = x.reshape(-1, ch).mean(axis=1) if ch > 1 else x
            if sr_in != SR:
                x = np.interp(np.linspace(0, 1, int(round(len(x) * SR / sr_in)), endpoint=False), np.linspace(0, 1, len(x), endpoint=False), x)
            return x[: int(3.0 * SR)], p.name
    t = np.arange(int(2.4 * SR)) / SR
    return sum((0.4 / k) * np.sin(2 * np.pi * (200 * k) * t) for k in range(1, 7)) * (0.5 + 0.5 * np.sin(2 * np.pi * 3 * t)), "builtin_fallback"


def save_group(out_dir: Path, tracks: dict[str, np.ndarray]) -> float:
    out_dir.mkdir(parents=True, exist_ok=True)
    fade = int(0.015 * SR)
    faded = {}
    for k, v in tracks.items():
        y = np.array(v, dtype=np.float64, copy=True)
        n = min(fade, len(y) // 2)
        if n > 0:
            r = np.sin(np.linspace(0.0, np.pi / 2.0, n)) ** 2
            y[:n] *= r; y[-n:] *= r[::-1]
        faded[k] = y
    ref = next(iter(faded.values()))
    g = (10.0 ** (-18.0 / 20.0)) / max(float(np.sqrt(np.mean(ref ** 2))), 1e-9)
    g = min(g, 0.94 / max(max(float(np.max(np.abs(v))) for v in faded.values()), 1e-9))
    for name, y in faded.items():
        pcm = np.clip(np.round(y * g * 32767.0), -32767, 32767).astype(np.int16)
        with wave.open(str(out_dir / f"{name}.wav"), "wb") as wf:
            wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(SR); wf.writeframes(pcm.tobytes())
    return g


def delay_grid(n_frames: int, delays: list[int]) -> tuple[np.ndarray, int, bool]:
    grid = np.full((n_frames + max(delays), len(delays)), -1, dtype=int)
    for q, d in enumerate(delays):
        grid[d : d + n_frames, q] = np.arange(n_frames)
    pairs = sum(1 for a in range(len(delays)) for b in range(a + 1, len(delays)) if delays[a] < delays[b])
    return grid, pairs, pairs == len(delays) * (len(delays) - 1) // 2


def main() -> int:
    ap = argparse.ArgumentParser(description="Toy 06: Multi-stream Delay Pattern desync vs causal alignment.")
    ap.add_argument("--in", dest="in_wav", default=None)
    ap.add_argument("--out", default=str(Path(tempfile.gettempdir()) / "omni_toys" / "toy06"))
    ap.add_argument("--student", action="store_true", help="Hook ch04 todo_e04_02_delay_grid_and_causality.")
    args = ap.parse_args()
    x, src = load_audio(args.in_wav)
    spec, freqs = np.fft.rfft(x), np.fft.rfftfreq(len(x), 1.0 / SR)
    streams = [np.fft.irfft(spec * ((freqs >= lo) & (freqs < hi)), n=len(x)) for lo, hi in BANDS]
    delays, hop = [0, 2, 4, 6], int(0.04 * SR)
    grid, pairs, all_causal = delay_grid(6, delays)
    st_msg = ""
    if args.student:
        root = Path(__file__).resolve().parents[2]
        if (root / "codes/chapters").is_dir() and str(root) not in sys.path:
            sys.path.insert(0, str(root))
        try:
            g_s, p_s, c_s = importlib.import_module("codes.chapters.ch04.student.stubs").todo_e04_02_delay_grid_and_causality(6, delays)
            ok = np.array_equal(g_s, grid) and int(p_s) == pairs and bool(c_s) == all_causal
            st_msg = "[GREEN STUDENT PASS] E06-02 Delay Pattern 网格与因果性验收通过！" if ok else "[RED STUDENT CHECK] E06-02 输出不匹配，请运行 omni_lab.py check E06-02。"
        except NotImplementedError:
            st_msg = "[STUDENT TODO] 未实现 codes/chapters/ch04/student/stubs.py::todo_e04_02_delay_grid_and_causality (E06-02)；先听错位重影崩塌，填完后运行 python3 scripts/omni_lab.py check E06-02。"
        except ImportError:
            st_msg = "[STANDALONE] 脱离仓库运行，跳过 student 校验。"
    n_pad = len(x) + max(delays) * hop
    desync, aligned = np.zeros(n_pad), np.zeros(n_pad)
    for st, d in zip(streams, delays):
        desync[d * hop : d * hop + len(x)] += st
        aligned[: len(x)] += st
    desync, aligned = desync[: len(x)], aligned[: len(x)]
    snr = lambda y: float(10 * np.log10(np.mean(x ** 2) / max(np.mean((y - x) ** 2), 1e-12)))
    tracks = {"01_ref_aligned": x, "02_collapse_delay_desync_ghost": desync, "03_ok_delay_compensated": aligned}
    gain = save_group(Path(args.out), tracks)
    print(f"=== Toy 06: 多流 Delay Pattern 错位重影 vs 正确阶梯对齐 (src={src}, gain={20*np.log10(gain):+.1f} dB) ===")
    for s_i in range(min(6, len(grid))):
        print(f"  s={s_i}: [" + " ".join(f"f{v}" if v >= 0 else ".." for v in grid[s_i]) + "]")
    print(f"  未补偿错位叠加: SNR={snr(desync):+5.1f} dB (高频滞后240ms) [RED COLLAPSE] 撕裂重影声")
    print(f"  阶梯反延迟对齐: SNR={snr(aligned):+5.1f} dB (因果对 {pairs}/6={all_causal}) [GREEN OK] 清晰单人声")
    if st_msg:
        print(f"  {st_msg}")
    print(f"  WAV输出: {args.out} (共 {len(tracks)} 段，-18 dBFS 共享增益)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
