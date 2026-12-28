#!/usr/bin/env python3
"""Toy 02: RVQ Q=1 metallic buzz vs Q=4 clean & 160ms hard-cut clicks vs 50% sqrt(Hann) WOLA (<=118 lines)."""
from __future__ import annotations
import argparse, importlib, sys, tempfile, wave
from pathlib import Path
import numpy as np

SR, BREAK_MODES = 16000, ("rvq_q1", "hardcut_160ms")

def load_audio(in_wav: str | None) -> tuple[np.ndarray, str]:
    root = Path(__file__).resolve().parents[2]
    for p in ([Path(in_wav)] if in_wav else []) + [root / "assets/audio/v2/hero/hero_zh_cafe_clean_3200ms.wav", root / "assets/audio/real_voice/downloaded/zh_female_clean.wav"]:
        if p.is_file():
            with wave.open(str(p), "rb") as wf:
                sr_in, ch = wf.getframerate(), wf.getnchannels()
                x = np.frombuffer(wf.readframes(wf.getnframes()), np.int16).astype(np.float64) / 32768.0
            x = x.reshape(-1, ch).mean(axis=1) if ch > 1 else x
            if sr_in != SR:
                x = np.interp(np.linspace(0, 1, int(round(len(x) * SR / sr_in)), endpoint=False), np.linspace(0, 1, len(x), endpoint=False), x)
            return x[: int(3.2 * SR)], p.name
    t = np.arange(int(2.4 * SR)) / SR
    return 0.45 * np.sin(2 * np.pi * 190 * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 3 * t)) + 0.2 * np.sin(2 * np.pi * 760 * t), "builtin_fallback"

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

def build_rvq(x: np.ndarray, n_q: int, student_fn=None) -> tuple[np.ndarray, float]:
    z = x[: (len(x) // 32) * 32].reshape(-1, 32); rng, res, cbs = np.random.default_rng(42), z.copy(), []
    for _ in range(4):
        cb = res[rng.choice(len(z), size=min(16, len(z)), replace=False)].copy()
        for _ in range(4):
            a = np.argmin(np.sum((res[:, None, :] - cb[None, :, :]) ** 2, axis=-1), axis=1)
            for j in range(len(cb)):
                if np.any(a == j): cb[j] = res[a == j].mean(axis=0)
        cbs.append(cb); res = res - cb[np.argmin(np.sum((res[:, None, :] - cb[None, :, :]) ** 2, axis=-1), axis=1)]
    if student_fn is not None:
        d = student_fn(z, cbs, n_q)
        return sum(cbs[q][d["indices"][:, q]] for q in range(n_q)).reshape(-1), float(d["stage_snr_db"][-1])
    rec, cur = np.zeros_like(z), z.copy()
    for q in range(n_q):
        a = np.argmin(np.sum((cur[:, None, :] - cbs[q][None, :, :]) ** 2, axis=-1), axis=1); rec += cbs[q][a]; cur -= cbs[q][a]
    return rec.reshape(-1), float(10 * np.log10(np.mean(z ** 2) / max(np.mean((z - rec) ** 2), 1e-12)))

def block_codec(seg: np.ndarray) -> np.ndarray:
    sp = np.fft.rfft(seg); k = max(1, int(round(len(sp) * 0.06))); idx = np.argpartition(np.abs(sp), -k)[-k:]
    mag, step = np.abs(sp[idx]), max(float(np.max(np.abs(sp[idx]))) / 7.0, 1e-9)
    sp_q = np.zeros_like(sp); sp_q[idx] = np.round(mag / step) * step * np.exp(1j * np.angle(sp[idx]))
    return np.fft.irfft(sp_q, n=len(seg))

def block_hardcut_vs_wola(x: np.ndarray, blk: int = 2560) -> tuple[np.ndarray, np.ndarray, float, float]:
    n, hop = (len(x) // blk) * blk, blk // 2; xb, win = x[:n], np.sqrt(np.hanning(blk) + 1e-12)
    y_hc = np.concatenate([block_codec(xb[s : s + blk]) for s in range(0, n, blk)])
    xp = np.pad(xb, (hop, hop)); out, norm = np.zeros(len(xp)), np.zeros(len(xp))
    for s in range(0, len(xp) - blk + 1, hop):
        out[s : s + blk] += block_codec(xp[s : s + blk] * win) * win; norm[s : s + blk] += win ** 2
    y_ola = (out / np.maximum(norm, 1e-6))[hop : hop + n]; seams = range(blk, n, blk)
    j_hc = float(np.mean([abs(y_hc[s] - y_hc[s - 1]) for s in seams])) if n > blk else 0.0
    j_ola = float(np.mean([abs(y_ola[s] - y_ola[s - 1]) for s in seams])) if n > blk else 0.0
    return y_hc, y_ola, j_hc, j_ola

def verify() -> int:
    t = np.arange(int(1.6 * SR)) / SR
    sig = 0.5 * np.sin(2 * np.pi * 223.0 * t) + 0.25 * np.sin(2 * np.pi * 717.0 * t)
    _, s1 = build_rvq(sig, 1); _, s4 = build_rvq(sig, 4); _, _, j_hc, j_ola = block_hardcut_vs_wola(sig)
    ratio = j_hc / max(j_ola, 1e-9); ok = (s4 > s1 + 4.0) and (ratio > 2.5)
    print(f"[{'VERIFY PASS' if ok else 'VERIFY FAIL'}] Toy 02: RVQ SNR Q1={s1:.2f}dB < Q4={s4:.2f}dB, seam_jump hardcut/wola={ratio:.2f}x")
    return 0 if ok else 1

def main() -> int:
    ap = argparse.ArgumentParser(description="Toy 02: RVQ Q=1 metallic buzz vs Q=4 & 160ms hard-cut vs WOLA.")
    ap.add_argument("--in", dest="in_wav", default=None); ap.add_argument("--out", default=str(Path(tempfile.gettempdir()) / "omni_toys" / "toy02"))
    ap.add_argument("--student", action="store_true"); ap.add_argument("--verify", action="store_true")
    ap.add_argument("--break", dest="break_mode", nargs="?", const="rvq_q1", default=None)
    args = ap.parse_args()
    if args.verify: return verify()
    if args.break_mode and args.break_mode not in BREAK_MODES and args.break_mode != "default":
        print(f"[ERROR] Unknown --break {args.break_mode!r}; expected one of {BREAK_MODES}", file=sys.stderr); return 2
    x, src = load_audio(args.in_wav); q1, snr1 = build_rvq(x, 1); q4, snr4, st_msg = *build_rvq(x, 4), ""
    if args.student:
        root = Path(__file__).resolve().parents[2]
        if (root / "codes/chapters").is_dir() and str(root) not in sys.path: sys.path.insert(0, str(root))
        try:
            q4, snr4 = build_rvq(x, 4, student_fn=importlib.import_module("codes.chapters.ch03.student.stubs").todo_e03_08_rvq_loop)
            st_msg = f"[GREEN STUDENT PASS] E03-08 RVQ 循环验收通过 (Q=4 SNR={snr4:.1f} dB)！"
        except NotImplementedError:
            st_msg = "[STUDENT TODO] 未实现 codes/chapters/ch03/student/stubs.py::todo_e03_08_rvq_loop (E03-08)；填完后运行 python3 scripts/omni_lab.py check E03-08。"
        except ImportError:
            st_msg = "[STANDALONE] 脱离仓库运行，跳过 student 校验。"
    y_hc, y_ola, j_hc, j_ola = block_hardcut_vs_wola(x); n = min(len(q1), len(y_hc))
    snr = lambda y: float(10 * np.log10(np.mean(x[:n] ** 2) / max(np.mean((y[:n] - x[:n]) ** 2), 1e-12)))
    tracks = {"01_ref_clean": x[:n], "02_collapse_rvq_q1_metal": q1[:n], "03_collapse_hardcut_160ms_click": y_hc[:n], "04_ok_wola_160ms_hann": y_ola[:n], "05_ok_rvq_q4_clean": q4[:n]}
    gain = save_group(Path(args.out), tracks)
    bar = lambda v, hi: "█" * int(round(np.clip(v / max(hi, 1e-9), 0, 1) * 16)) + "░" * (16 - int(round(np.clip(v / max(hi, 1e-9), 0, 1) * 16)))
    print(f"=== Toy 02: RVQ Q=1 金属电音 vs Q=4 + 160ms 硬切 vs 50% WOLA (src={src}, gain={20*np.log10(gain):+.1f} dB) ===")
    if args.break_mode:
        bm = "rvq_q1" if args.break_mode == "default" else args.break_mode
        print(f"  [BREAK MODE: {bm}] 聚焦崩塌 -> Q1 SNR={snr1:.1f}dB vs Q4={snr4:.1f}dB, 硬切缝跳={j_hc:.4f} vs WOLA={j_ola:.4f}")
    print(f"  RVQ Q=1 |{bar(snr1, 16)}| {snr1:5.1f}dB [RED] | Q=4 |{bar(snr4, 16)}| {snr4:5.1f}dB [GREEN]")
    print(f"  160ms硬切 |{bar(j_hc, 0.15)}| 缝跳={j_hc:.4f} SNR={snr(y_hc):+5.1f}dB | WOLA |{bar(j_ola, 0.15)}| 缝跳={j_ola:.4f} ({j_hc/max(j_ola,1e-9):.1f}x降跳)")
    if st_msg: print(f"  {st_msg}")
    print(f"  WAV输出: {args.out} (共 {len(tracks)} 段，-18 dBFS 共享增益)")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
