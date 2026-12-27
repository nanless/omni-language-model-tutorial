#!/usr/bin/env python3
"""Toy 03: Coarse semantic quantization flattening Mandarin four-tone f0 (<=120 lines)."""
from __future__ import annotations
import argparse, importlib, sys, tempfile, wave
from pathlib import Path
import numpy as np

SR, BARS = 16000, "▁▂▃▄▅▆▇█"


def load_tones(in_wav: str | None) -> tuple[np.ndarray, str]:
    root = Path(__file__).resolve().parents[2]
    cands = ([Path(in_wav)] if in_wav else []) + [
        root / "assets/audio/real_voice/downloaded/zh_four_tones.wav",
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
            return x[: int(3.2 * SR)], p.name
    seg = int(0.6 * SR); t = np.arange(seg) / SR
    tones = [np.full_like(t, 260.0), np.linspace(170, 290, seg), 220 - 80 * np.sin(np.pi * t / 0.6), np.linspace(300, 140, seg)]
    return np.concatenate([(np.sin(np.pi * np.arange(seg) / seg) ** 0.5) * (0.6 * np.sin(2 * np.pi * np.cumsum(f) / SR) + 0.3 * np.sin(4 * np.pi * np.cumsum(f) / SR)) for f in tones]), "builtin_four_tones"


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


def track_f0(x: np.ndarray, hop: int = 160, win: int = 480) -> tuple[np.ndarray, np.ndarray]:
    nf = 1 + max(0, (len(x) - win) // hop)
    f0, rms = np.zeros(nf), np.zeros(nf)
    lo, hi = SR // 380, SR // 85
    for i in range(nf):
        fr = x[i * hop : i * hop + win]
        rms[i] = float(np.sqrt(np.mean(fr ** 2)))
        ac = np.correlate(fr, fr, mode="full")[win - 1 :]
        if rms[i] > 0.015 and ac[0] > 1e-9:
            lag = lo + int(np.argmax(ac[lo:hi]))
            f0[i] = SR / lag if ac[lag] / ac[0] > 0.3 else 0.0
    return f0, rms


def resynth(x: np.ndarray, f0_q: np.ndarray, rms: np.ndarray, hop: int = 160) -> np.ndarray:
    idx, c = np.arange(len(x)), np.arange(len(f0_q)) * hop + hop // 2
    ph = 2 * np.pi * np.cumsum(np.interp(idx, c, np.where(f0_q > 0, f0_q, 180.0))) / SR
    harm = sum((0.7 ** (k - 1)) * np.sin(k * ph) for k in range(1, 6)) / 2.2
    hp = x - np.convolve(x, np.ones(9) / 9.0, mode="same")
    return 0.85 * np.interp(idx, c, rms) * np.interp(idx, c, (f0_q > 0).astype(float)) * harm + 0.35 * hp


def main() -> int:
    ap = argparse.ArgumentParser(description="Toy 03: Coarse VQ flattening Mandarin 4-tone f0.")
    ap.add_argument("--in", dest="in_wav", default=None)
    ap.add_argument("--out", default=str(Path(tempfile.gettempdir()) / "omni_toys" / "toy03"))
    ap.add_argument("--student", action="store_true", help="Hook ch03 todo_e03_03_vq_ste_step.")
    args = ap.parse_args()
    x, src = load_tones(args.in_wav)
    f0, rms = track_f0(x)
    vm = f0 > 0
    f0_flat = np.where(vm, float(np.median(f0[vm])) if np.any(vm) else 190.0, 0.0)
    cb = np.linspace(95.0, 340.0, 16)[:, None]
    f0_fine, st_msg = f0.copy(), ""
    f0_fine[vm] = cb[np.argmin(np.abs(f0[vm][:, None] - cb.T), axis=1), 0]
    if args.student:
        root = Path(__file__).resolve().parents[2]
        if (root / "codes/chapters").is_dir() and str(root) not in sys.path:
            sys.path.insert(0, str(root))
        try:
            z = f0[vm][:, None] if np.any(vm) else np.array([[180.0]])
            f0_fine[vm] = cb[importlib.import_module("codes.chapters.ch03.student.stubs").todo_e03_03_vq_ste_step(z, cb, np.ones_like(z), 0.25)["indices"], 0]
            st_msg = "[GREEN STUDENT PASS] E03-03 VQ-STE 验收通过，已用你的细码本保留四声 f0！"
        except NotImplementedError:
            st_msg = "[STUDENT TODO] 未实现 codes/chapters/ch03/student/stubs.py::todo_e03_03_vq_ste_step (E03-03)；填完后运行 python3 scripts/omni_lab.py check E03-03。"
        except ImportError:
            st_msg = "[STANDALONE] 脱离仓库运行，跳过 student 校验。"
    tracks = {"01_ref_four_tones": x, "02_collapse_f0_flattened": resynth(x, f0_flat, rms), "03_ok_f0_preserved": resynth(x, f0_fine, rms)}
    gain = save_group(Path(args.out), tracks)
    s = lambda a: float(np.std(a[vm])) if np.any(vm) else 0.0
    spark = lambda a: "-" * 36 if not np.any(a > 0) else "".join(BARS[int(np.clip((p - 90) / 250 * 7, 0, 7))] for p in np.interp(np.linspace(0, np.sum(a > 0) - 1, 36), np.arange(np.sum(a > 0)), a[a > 0]))
    print(f"=== Toy 03: 语义粗量化压平普通话四声 f0 (src={src}, gain={20*np.log10(gain):+.1f} dB) ===")
    print(f"  原始四声 f0 |{spark(f0)}| std={s(f0):5.1f} Hz")
    print(f"  1级粗量化   |{spark(f0_flat)}| std={s(f0_flat):5.1f} Hz [RED COLLAPSE] 四声完全压平")
    print(f"  16级细码本  |{spark(f0_fine)}| std={s(f0_fine):5.1f} Hz [GREEN OK]     声调轮廓保留")
    if st_msg:
        print(f"  {st_msg}")
    print(f"  WAV输出: {args.out} (共 {len(tracks)} 段，-18 dBFS 共享增益)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
