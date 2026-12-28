#!/usr/bin/env python3
"""Toy 03: Coarse semantic VQ flattening Mandarin 4-tone f0 via 12-order LPC resynthesis (<=118 lines)."""
from __future__ import annotations
import argparse, importlib, sys, tempfile, wave
from pathlib import Path
import numpy as np

SR, BARS, BREAK_MODES = 16000, "▁▂▃▄▅▆▇█", ("f0_flat",)

def synth_four_tones() -> np.ndarray:
    seg, t = int(0.6 * SR), np.arange(int(0.6 * SR)) / SR
    tones = [np.full_like(t, 260.0), np.linspace(170, 290, seg), 220 - 80 * np.sin(np.pi * t / 0.6), np.linspace(300, 140, seg)]
    return np.concatenate([(np.sin(np.pi * np.arange(seg) / seg) ** 0.5) * (0.6 * np.sin(2 * np.pi * np.cumsum(f) / SR) + 0.3 * np.sin(4 * np.pi * np.cumsum(f) / SR)) for f in tones])

def load_tones(in_wav: str | None) -> tuple[np.ndarray, str]:
    root = Path(__file__).resolve().parents[2]
    for p in ([Path(in_wav)] if in_wav else []) + [root / "assets/audio/real_voice/downloaded/zh_four_tones.wav", root / "assets/audio/v2/hero/hero_zh_cafe_clean_3200ms.wav", root / "assets/audio/real_voice/downloaded/zh_female_clean.wav"]:
        if p.is_file():
            with wave.open(str(p), "rb") as wf:
                sr_in, ch = wf.getframerate(), wf.getnchannels()
                x = np.frombuffer(wf.readframes(wf.getnframes()), np.int16).astype(np.float64) / 32768.0
            x = x.reshape(-1, ch).mean(axis=1) if ch > 1 else x
            if sr_in != SR: x = np.interp(np.linspace(0, 1, int(round(len(x) * SR / sr_in)), endpoint=False), np.linspace(0, 1, len(x), endpoint=False), x)
            return x[: int(3.2 * SR)], p.name
    return synth_four_tones(), "builtin_four_tones"

def save_group(out_dir: Path, tracks: dict[str, np.ndarray]) -> float:
    out_dir.mkdir(parents=True, exist_ok=True); fade, faded = int(0.015 * SR), {}
    for k, v in tracks.items():
        y, n = np.array(v, dtype=np.float64, copy=True), min(fade, len(v) // 2)
        if n > 0: r = np.sin(np.linspace(0.0, np.pi / 2.0, n)) ** 2; y[:n] *= r; y[-n:] *= r[::-1]
        faded[k] = y
    g = min((10.0 ** (-18.0 / 20.0)) / max(float(np.sqrt(np.mean(next(iter(faded.values())) ** 2))), 1e-9), 0.94 / max(max(float(np.max(np.abs(v))) for v in faded.values()), 1e-9))
    for name, y in faded.items():
        pcm = np.clip(np.round(y * g * 32767.0), -32767, 32767).astype(np.int16)
        with wave.open(str(out_dir / f"{name}.wav"), "wb") as wf: wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(SR); wf.writeframes(pcm.tobytes())
    return g

def track_f0(x: np.ndarray, hop: int = 160, win: int = 480) -> np.ndarray:
    nf, lo, hi = 1 + max(0, (len(x) - win) // hop), SR // 380, SR // 85; f0 = np.zeros(nf)
    for i in range(nf):
        fr = x[i * hop : i * hop + win]
        if float(np.sqrt(np.mean(fr ** 2))) > 0.015:
            ac = np.correlate(fr, fr, mode="full")[win - 1 :]; lag = lo + int(np.argmax(ac[lo:hi]))
            if ac[0] > 1e-9 and ac[lag] / ac[0] > 0.35: f0[i] = SR / lag
    return f0

def lpc_levinson(fr: np.ndarray, order: int = 12, bw: float = 0.96) -> np.ndarray:
    r = np.correlate(fr, fr, mode="full")[len(fr) - 1 : len(fr) + order + 1]; r[0] = max(float(r[0]) * 1.002, 1e-9); a, e = np.zeros(order), float(r[0])
    for m in range(order):
        k = float(np.clip((r[m + 1] - float(np.dot(a[:m], r[m:0:-1]))) / max(e, 1e-9), -0.94, 0.94)); an = a.copy(); an[m] = k
        if m > 0: an[:m] = a[:m] - k * a[m - 1 :: -1]
        a, e = an, e * (1.0 - k * k)
    return np.concatenate(([1.0], -a * (bw ** np.arange(1, order + 1))))

def lpc_resynth(x: np.ndarray, f0_q: np.ndarray, hop: int = 160, win_len: int = 320, order: int = 12) -> np.ndarray:
    xp = np.empty_like(x); xp[0] = x[0]; xp[1:] = x[1:] - 0.93 * x[:-1]
    idx, c = np.arange(len(x)), np.arange(len(f0_q)) * hop + win_len // 2
    f0_s, v_s = np.interp(idx, c, np.where(f0_q > 0, f0_q, 160.0)), np.interp(idx, c, (f0_q > 0).astype(float))
    phi = np.cumsum(f0_s / SR) % 1.0
    gl = np.where(phi < 0.4, 0.5 * (1.0 - np.cos(np.pi * phi / 0.4)), np.where(phi < 0.56, np.cos(0.5 * np.pi * (phi - 0.4) / 0.16), 0.0))
    gd = np.diff(gl, prepend=gl[0]); gd /= max(float(np.std(gd)), 1e-6)
    exc = v_s * gd + (1.0 - v_s) * np.random.default_rng(3).normal(0.0, 0.7, len(x))
    win, swin, n_fft = np.hanning(win_len), np.sqrt(np.hanning(win_len) + 1e-12), 1024; out, norm = np.zeros(len(x)), np.zeros(len(x))
    for i in range(1 + max(0, (len(x) - win_len) // hop)):
        s = i * hop; orig = xp[s : s + win_len]
        syn = np.fft.irfft(np.fft.rfft(exc[s : s + win_len] * swin, n=n_fft) / np.fft.rfft(lpc_levinson(orig * win, order), n=n_fft), n=n_fft)[:win_len]
        out[s : s + win_len] += (syn * (float(np.sqrt(np.mean((orig * swin) ** 2))) / max(float(np.sqrt(np.mean((syn * swin) ** 2))), 1e-8))) * swin; norm[s : s + win_len] += swin ** 2
    yp = out / np.maximum(norm, 1e-6); n_f = 1 << int(np.ceil(np.log2(len(yp) + 256)))
    y = np.fft.irfft(np.fft.rfft(yp, n=n_f) / (1.0 - 0.93 * np.exp(-1j * 2.0 * np.pi * np.fft.rfftfreq(n_f))), n=n_f)[: len(yp)]
    return y * (float(np.sqrt(np.mean(x ** 2))) / max(float(np.sqrt(np.mean(y ** 2))), 1e-9))

def verify() -> int:
    x = synth_four_tones(); f0 = track_f0(x); vm = f0 > 0; f0_flat = np.where(vm, float(np.median(f0[vm])), 0.0)
    cb = np.linspace(95.0, 340.0, 16); f0_fine = np.where(vm, cb[np.argmin(np.abs(f0[:, None] - cb[None, :]), axis=1)], 0.0)
    u = np.random.default_rng(7).normal(0, 1, 4000); ar = np.zeros(4000); a1, a2 = -2.0 * 0.75 * np.cos(2 * np.pi * 2400.0 / SR), 0.75 ** 2
    for i in range(2, 4000): ar[i] = u[i] - a1 * ar[i - 1] - a2 * ar[i - 2]
    a_est = lpc_levinson(ar, order=2, bw=1.0); err = float(np.max(np.abs(a_est[1:] - np.array([a1, a2]))))
    ok = float(np.std(f0[vm])) > 25.0 and float(np.std(f0_flat[vm])) < 1e-12 and float(np.std(f0_fine[vm])) > 25.0 and bool(np.all(np.abs(np.roots(a_est)) < 1.0)) and err < 0.05
    print(f"[{'VERIFY PASS' if ok else 'VERIFY FAIL'}] Toy 03: f0_std orig={np.std(f0[vm]):.1f}Hz flat={np.std(f0_flat[vm]):.1e}Hz fine={np.std(f0_fine[vm]):.1f}Hz, AR2_err={err:.4f}")
    return 0 if ok else 1

def main() -> int:
    ap = argparse.ArgumentParser(description="Toy 03: Coarse VQ flattening Mandarin 4-tone f0 (12-order LPC).")
    ap.add_argument("--in", dest="in_wav", default=None); ap.add_argument("--out", default=str(Path(tempfile.gettempdir()) / "omni_toys" / "toy03"))
    ap.add_argument("--student", action="store_true"); ap.add_argument("--verify", action="store_true"); ap.add_argument("--break", dest="break_mode", nargs="?", const="f0_flat", default=None)
    args = ap.parse_args()
    if args.verify: return verify()
    if args.break_mode and args.break_mode not in BREAK_MODES and args.break_mode != "default":
        print(f"[ERROR] Unknown --break {args.break_mode!r}; expected one of {BREAK_MODES}", file=sys.stderr); return 2
    x, src = load_tones(args.in_wav); f0 = track_f0(x); vm = f0 > 0; f0_flat = np.where(vm, float(np.median(f0[vm])) if np.any(vm) else 190.0, 0.0)
    cb, f0_fine, st_msg = np.linspace(95.0, 340.0, 16)[:, None], f0.copy(), ""; f0_fine[vm] = cb[np.argmin(np.abs(f0[vm][:, None] - cb.T), axis=1), 0]
    if args.student:
        root = Path(__file__).resolve().parents[2]
        if (root / "codes/chapters").is_dir() and str(root) not in sys.path: sys.path.insert(0, str(root))
        try:
            z = f0[vm][:, None] if np.any(vm) else np.array([[180.0]])
            f0_fine[vm] = cb[importlib.import_module("codes.chapters.ch03.student.stubs").todo_e03_03_vq_ste_step(z, cb, np.ones_like(z), 0.25)["indices"], 0]
            st_msg = "[GREEN STUDENT PASS] E03-03 VQ-STE 验收通过，已用你的细码本驱动 12 阶 LPC 保留四声 f0！"
        except NotImplementedError:
            st_msg = "[STUDENT TODO] 未实现 codes/chapters/ch03/student/stubs.py::todo_e03_03_vq_ste_step (E03-03)；填完后运行 python3 scripts/omni_lab.py check E03-03。"
        except ImportError: st_msg = "[STANDALONE] 脱离仓库运行，跳过 student 校验。"
    tracks = {"01_ref_four_tones": x, "02_collapse_f0_flattened": lpc_resynth(x, f0_flat), "03_ok_f0_preserved": lpc_resynth(x, f0_fine)}
    gain = save_group(Path(args.out), tracks); s = lambda a: float(np.std(a[vm])) if np.any(vm) else 0.0
    spark = lambda a: "-" * 32 if not np.any(a > 0) else "".join(BARS[int(np.clip((p - 90) / 250 * 7, 0, 7))] for p in np.interp(np.linspace(0, np.sum(a > 0) - 1, 32), np.arange(np.sum(a > 0)), a[a > 0]))
    print(f"=== Toy 03: 12阶LPC共振峰保真 + 语义粗量化压平四声 f0 (src={src}, gain={20*np.log10(gain):+.1f} dB) ===")
    if args.break_mode: print(f"  [BREAK MODE: f0_flat] 1级粗量化将四声 f0 std={s(f0):.1f}Hz 彻底压平为 {s(f0_flat):.1f}Hz")
    print(f"  原始 |{spark(f0)}| {s(f0):4.1f}Hz | 1级压平 |{spark(f0_flat)}| {s(f0_flat):4.1f}Hz [RED] | 16级 |{spark(f0_fine)}| {s(f0_fine):4.1f}Hz [GREEN]")
    if st_msg: print(f"  {st_msg}")
    print(f"  WAV输出: {args.out} (共 {len(tracks)} 段，-18 dBFS 共享增益)")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
