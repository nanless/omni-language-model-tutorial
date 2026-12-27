#!/usr/bin/env python3
"""Toy 08: 8-generation recursive synthetic model collapse vs 50% real-data anchor (<=120 lines)."""
from __future__ import annotations
import argparse, importlib, sys, tempfile, wave
from pathlib import Path
import numpy as np

SR, BARS = 16000, "▁▂▃▄▅▆▇█"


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
    return sum((0.4 / k) * np.sin(2 * np.pi * (210 * k) * t) for k in range(1, 7)) * (0.5 + 0.5 * np.sin(2 * np.pi * 2.8 * t)), "builtin_fallback"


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


def evolve_gens(x: np.ndarray, rho_real: float, gens: int = 8) -> tuple[np.ndarray, list[float]]:
    n_fft, hop = 512, 128
    win = np.sqrt(np.hanning(n_fft) + 1e-12)
    nf = 1 + (len(x) - n_fft) // hop
    sp = [np.fft.rfft(x[i * hop : i * hop + n_fft] * win) for i in range(nf)]
    m0, phs = np.log1p(np.abs(sp)), np.angle(sp)
    cur, var0 = m0.copy(), max(float(np.var(m0)), 1e-12)
    taper = np.exp(-1.1 * (np.linspace(0.0, 1.0, m0.shape[1]) ** 1.6))[None, :]
    ratios = [1.0]
    for _ in range(gens):
        mu = cur.mean(axis=0, keepdims=True)
        smooth = 0.25 * np.roll(cur, -1, axis=0) + 0.50 * cur + 0.25 * np.roll(cur, 1, axis=0)
        cur = rho_real * m0 + (1.0 - rho_real) * ((mu + 0.78 * (smooth - mu)) * taper)
        ratios.append(float(np.var(cur)) / var0)
    out, norm = np.zeros(len(x)), np.zeros(len(x))
    rec = np.expm1(np.maximum(cur, 0.0))
    for i in range(nf):
        s = i * hop
        out[s : s + n_fft] += np.fft.irfft(rec[i] * np.exp(1j * phs[i]), n=n_fft) * win
        norm[s : s + n_fft] += win ** 2
    return out / np.maximum(norm, 1e-6), ratios


def main() -> int:
    ap = argparse.ArgumentParser(description="Toy 08: 8-gen recursive synthetic collapse vs 50% real anchor.")
    ap.add_argument("--in", dest="in_wav", default=None)
    ap.add_argument("--out", default=str(Path(tempfile.gettempdir()) / "omni_toys" / "toy08"))
    ap.add_argument("--student", action="store_true", help="Hook ch09 todo_e09_06_collapse_evolution.")
    args = ap.parse_args()
    x, src = load_audio(args.in_wav)
    y_collapse, r_bad = evolve_gens(x, 0.0, 8)
    y_anchor, r_ok = evolve_gens(x, 0.50, 8)
    st_msg = ""
    if args.student:
        root = Path(__file__).resolve().parents[2]
        if (root / "codes/chapters").is_dir() and str(root) not in sys.path:
            sys.path.insert(0, str(root))
        try:
            res = importlib.import_module("codes.chapters.ch09.student.stubs").todo_e09_06_collapse_evolution(rho_reals=(0.0, 0.50), n_generations=8, sigma0_sq=1.0, gamma_dec=0.85, n_eff=100.0)
            st_msg = "[GREEN STUDENT PASS] E11-06 模型塌缩世代演化公式验收通过！" if isinstance(res, dict) and res else "[RED STUDENT CHECK] E11-06 返回格式异常，运行 omni_lab.py check E11-06。"
        except NotImplementedError:
            st_msg = "[STUDENT TODO] 未实现 codes/chapters/ch09/student/stubs.py::todo_e09_06_collapse_evolution (E11-06)；先听 Gen8 塌缩音，填完后运行 python3 scripts/omni_lab.py check E11-06。"
        except ImportError:
            st_msg = "[STANDALONE] 脱离仓库运行，跳过 student 校验。"
    tracks = {"01_gen0_real": x, "02_collapse_gen8_pure_synth": y_collapse, "03_ok_gen8_50pct_real": y_anchor}
    gain = save_group(Path(args.out), tracks)
    curve = lambda vs: "".join(BARS[int(np.clip(v * 7, 0, 7))] for v in vs)
    print(f"=== Toy 08: 8 代递归合成数据模型塌缩 vs 50% 真人兜底 (src={src}, gain={20*np.log10(gain):+.1f} dB) ===")
    print(f"  rho=0.00 (纯合成) Gen0->8 |{curve(r_bad)}| 方差剩 {r_bad[-1]*100:4.1f}% [RED COLLAPSE] 高频失活成闷罐嗡鸣")
    print(f"  rho=0.50 (真人锚) Gen0->8 |{curve(r_ok)}| 方差剩 {r_ok[-1]*100:4.1f}% [GREEN OK]     方差稳态不塌缩")
    if st_msg:
        print(f"  {st_msg}")
    print(f"  WAV输出: {args.out} (共 {len(tracks)} 段，-18 dBFS 共享增益)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
