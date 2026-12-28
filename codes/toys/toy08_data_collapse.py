#!/usr/bin/env python3
"""Toy 08: 8-gen finite-sample recursive synthetic model collapse vs 50% real-data anchor (<=118 lines)."""
from __future__ import annotations
import argparse, importlib, sys, tempfile, wave
from pathlib import Path
import numpy as np

SR, BARS, BREAK_MODES = 16000, "▁▂▃▄▅▆▇█", ("pure_synth",)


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
            return x[: int(3.0 * SR)], p.name
    t = np.arange(int(2.4 * SR)) / SR
    return sum((0.4 / k) * np.sin(2 * np.pi * (210 * k) * t) for k in range(1, 7)) * (0.5 + 0.5 * np.sin(2 * np.pi * 2.8 * t)), "builtin_fallback"


def save_group(out_dir: Path, tracks: dict[str, np.ndarray]) -> float:
    out_dir.mkdir(parents=True, exist_ok=True)
    fade, faded = int(0.015 * SR), {}
    for k, v in tracks.items():
        y, n = np.array(v, dtype=np.float64, copy=True), min(fade, len(v) // 2)
        if n > 0: r = np.sin(np.linspace(0.0, np.pi / 2.0, n)) ** 2; y[:n] *= r; y[-n:] *= r[::-1]
        faded[k] = y
    g = min((10.0 ** (-18.0 / 20.0)) / max(float(np.sqrt(np.mean(next(iter(faded.values())) ** 2))), 1e-9), 0.94 / max(max(float(np.max(np.abs(v))) for v in faded.values()), 1e-9))
    for name, y in faded.items():
        pcm = np.clip(np.round(y * g * 32767.0), -32767, 32767).astype(np.int16)
        with wave.open(str(out_dir / f"{name}.wav"), "wb") as wf:
            wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(SR); wf.writeframes(pcm.tobytes())
    return g


def evolve_gens(x: np.ndarray, rho_real: float, gens: int = 8, n_eff: int = 48, gamma_dec: float = 0.85) -> tuple[np.ndarray, list[float]]:
    n_fft, hop = 512, 128; win = np.sqrt(np.hanning(n_fft) + 1e-12); nf = 1 + (len(x) - n_fft) // hop
    sp = np.array([np.fft.rfft(x[i * hop : i * hop + n_fft] * win) for i in range(nf)])
    m0, phs = np.abs(sp), np.angle(sp)
    cur, var0, rng = m0.copy(), max(float(np.var(m0)), 1e-12), np.random.default_rng(11)
    f_shrink = np.sqrt(gamma_dec) * np.exp(-0.35 * (np.linspace(0.0, 1.0, m0.shape[1]) ** 1.5))[None, :]
    ratios = [1.0]
    for _ in range(gens):
        mu_hat = cur[rng.integers(0, nf, size=n_eff)].mean(axis=0, keepdims=True)
        synth = 0.65 * mu_hat + (cur - mu_hat) * np.sqrt((n_eff - 1.0) / n_eff) * f_shrink
        cur = np.maximum(rho_real * m0 + (1.0 - rho_real) * synth, 0.0)
        ratios.append(float(np.var(cur)) / var0)
    out, norm = np.zeros(len(x)), np.zeros(len(x))
    for i in range(nf):
        s = i * hop; out[s : s + n_fft] += np.fft.irfft(cur[i] * np.exp(1j * phs[i]), n=n_fft) * win; norm[s : s + n_fft] += win ** 2
    return out / np.maximum(norm, 1e-6), ratios


def theory_var(rho: float, gens: int = 8, gamma_dec: float = 0.85, n_eff: float = 100.0) -> tuple[float, float, float]:
    alpha = gamma_dec * (1.0 - 1.0 / n_eff); q = (1.0 - rho) * alpha; s_inf = rho / (1.0 - q)
    return alpha, s_inf, s_inf + (1.0 - s_inf) * (q ** gens)


def verify() -> int:
    alpha, _, v0_c = theory_var(0.0, 8); _, inf5, v5_c = theory_var(0.50, 8)
    s0, s5 = 1.0, 1.0
    for _ in range(8):
        s0 = (1.0 - 0.0) * alpha * s0; s5 = 0.50 + 0.50 * alpha * s5
    t = np.arange(int(1.2 * SR)) / SR
    sig = sum((0.4 / k) * np.sin(2 * np.pi * (210 * k) * t) for k in range(1, 6)) * (0.5 + 0.5 * np.sin(2 * np.pi * 3 * t))
    _, r_bad = evolve_gens(sig, 0.0, 8); _, r_ok = evolve_gens(sig, 0.50, 8)
    ok = abs(s0 - v0_c) < 1e-12 and abs(s5 - v5_c) < 1e-12 and v0_c < 0.28 and inf5 > 0.85 and r_bad[-1] < r_ok[-1]
    print(f"[{'VERIFY PASS' if ok else 'VERIFY FAIL'}] Toy 08: closed==iter err={max(abs(s0-v0_c),abs(s5-v5_c)):.2e}, gen8 rho0={v0_c:.4f} < rho0.5={v5_c:.4f}, emp {r_bad[-1]:.3f} < {r_ok[-1]:.3f}")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Toy 08: 8-gen finite-sample recursive collapse vs 50% real anchor.")
    ap.add_argument("--in", dest="in_wav", default=None); ap.add_argument("--out", default=str(Path(tempfile.gettempdir()) / "omni_toys" / "toy08"))
    ap.add_argument("--student", action="store_true", help="Hook ch09 todo_e09_06_collapse_evolution.")
    ap.add_argument("--break", dest="break_mode", nargs="?", const="pure_synth", default=None, help=f"Break mode {BREAK_MODES}.")
    ap.add_argument("--verify", action="store_true", help="Run non-circular mathematical/physical self-verification.")
    args = ap.parse_args()
    if args.verify: return verify()
    if args.break_mode and args.break_mode not in BREAK_MODES and args.break_mode != "default":
        print(f"[ERROR] Unknown --break {args.break_mode!r}; expected one of {BREAK_MODES}", file=sys.stderr); return 2
    x, src = load_audio(args.in_wav)
    y_collapse, r_bad = evolve_gens(x, 0.0, 8); y_anchor, r_ok = evolve_gens(x, 0.50, 8)
    alpha_t, _, v0_t = theory_var(0.0, 8); _, inf5, v5_t = theory_var(0.50, 8); st_msg = ""
    if args.student:
        root = Path(__file__).resolve().parents[2]
        if (root / "codes/chapters").is_dir() and str(root) not in sys.path: sys.path.insert(0, str(root))
        try:
            res = importlib.import_module("codes.chapters.ch09.student.stubs").todo_e09_06_collapse_evolution(rho_reals=(0.0, 0.50), n_generations=8, sigma0_sq=1.0, gamma_dec=0.85, n_eff=100.0)
            tr = res.get("trajectories", {}) if isinstance(res, dict) else {}
            ok = ("rho_0.00" in tr and "rho_0.50" in tr and np.allclose([res.get("alpha", -1.0), tr["rho_0.00"].get("gen10_var", -1.0), tr["rho_0.50"].get("gen10_var", -1.0), tr["rho_0.50"].get("sigma_inf_sq", -1.0)], [alpha_t, v0_t, v5_t, inf5], rtol=1e-4, atol=1e-5))
            st_msg = "[GREEN STUDENT PASS] E11-06 模型塌缩解析值 (rho=0.0/0.50 末代方差与稳态) 严格验收通过！" if ok else "[RED STUDENT CHECK] E11-06 解析方差不匹配，运行 omni_lab.py check E11-06。"
        except NotImplementedError:
            st_msg = "[STUDENT TODO] 未实现 codes/chapters/ch09/student/stubs.py::todo_e09_06_collapse_evolution (E11-06)；先听 Gen8 塌缩音，填完后运行 python3 scripts/omni_lab.py check E11-06。"
        except ImportError:
            st_msg = "[STANDALONE] 脱离仓库运行，跳过 student 校验。"
    tracks = {"01_gen0_real": x, "02_collapse_gen8_pure_synth": y_collapse, "03_ok_gen8_50pct_real": y_anchor}
    gain = save_group(Path(args.out), tracks)
    curve = lambda vs: "".join(BARS[int(np.clip(v * 7, 0, 7))] for v in vs)
    print(f"=== Toy 08: 8 代有限样本重采样模型塌缩 vs 50% 真人兜底 (src={src}, gain={20*np.log10(gain):+.1f} dB) ===")
    if args.break_mode: print(f"  [BREAK MODE: pure_synth] 0% 真人自喂 8 代后实测方差仅剩 {r_bad[-1]*100:.1f}% (理论 {v0_t*100:.1f}%)")
    print(f"  rho=0.00 (纯合成) Gen0->8 |{curve(r_bad)}| 实测谱方差剩 {r_bad[-1]*100:4.1f}% (理论 {v0_t*100:4.1f}%) [RED COLLAPSE]")
    print(f"  rho=0.50 (真人锚) Gen0->8 |{curve(r_ok)}| 实测谱方差剩 {r_ok[-1]*100:4.1f}% (稳态 {inf5*100:4.1f}%) [GREEN OK]")
    if st_msg: print(f"  {st_msg}")
    print(f"  WAV输出: {args.out} (共 {len(tracks)} 段，-18 dBFS 共享增益)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
