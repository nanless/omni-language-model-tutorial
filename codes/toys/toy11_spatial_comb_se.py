#!/usr/bin/env python3
"""Toy 11: Over-suppression hollow SE distortion (Oracle noise PSD baseline) & 2ms comb-filter barrel (<=118 lines)."""
from __future__ import annotations
import argparse, importlib, sys, tempfile, wave
from pathlib import Path
import numpy as np

SR, BARS, BREAK_MODES = 16000, "▁▂▃▄▅▆▇█", ("over_se", "comb_2ms")


def load_wav(cands: list[Path], kind: str) -> tuple[np.ndarray, str]:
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
    return (np.random.default_rng(19).normal(0, 0.12, len(t)), "builtin_noise") if kind == "noise" else (0.45 * np.sin(2 * np.pi * 220 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 3 * t)) + 0.25 * np.sin(2 * np.pi * 880 * t), "builtin_speech")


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


def spec_se(noisy: np.ndarray, noise: np.ndarray, alpha: float, floor: float) -> np.ndarray:
    n_fft, hop = 512, 128; win = np.sqrt(np.hanning(n_fft) + 1e-12); nf = 1 + (len(noisy) - n_fft) // hop
    n_psd = np.mean([np.abs(np.fft.rfft(noise[i * hop : i * hop + n_fft] * win)) ** 2 for i in range(nf)], axis=0)
    out, norm = np.zeros(len(noisy)), np.zeros(len(noisy))
    for i in range(nf):
        s = i * hop; sp = np.fft.rfft(noisy[s : s + n_fft] * win)
        g = np.maximum(floor, 1.0 - alpha * n_psd / np.maximum(np.abs(sp) ** 2, 1e-12))
        if alpha > 2.5: g = np.where(g < 0.45, 0.0, g)
        out[s : s + n_fft] += np.fft.irfft(sp * np.sqrt(g), n=n_fft) * win; norm[s : s + n_fft] += win ** 2
    return out / np.maximum(norm, 1e-6)


def verify() -> int:
    tau, g = 0.002, 0.88
    h = lambda f: abs(1.0 + g * np.exp(-2j * np.pi * f * tau))
    depth_db = 20.0 * np.log10((1.0 + g) / (1.0 - g))
    t = np.arange(SR) / SR; sp = 0.4 * np.sin(2 * np.pi * 250 * t); nz = np.random.default_rng(19).normal(0, 0.15, SR)
    over, ok_w = spec_se(sp + nz, nz, 3.4, 0.01), spec_se(sp + nz, nz, 1.0, 0.18)
    d_s = int(round(tau * SR)); comb = 0.55 * (sp + g * np.concatenate([np.zeros(d_s), sp[:-d_s]]))
    ok = (abs(h(250.0) - (1.0 - g)) < 1e-12 and abs(h(500.0) - (1.0 + g)) < 1e-12 and abs(depth_db - 23.8994) < 1e-3
          and float(np.sqrt(np.mean(comb[d_s:] ** 2))) < 0.15 * float(np.sqrt(np.mean(sp[d_s:] ** 2)))
          and float(np.sqrt(np.mean(over ** 2))) < float(np.sqrt(np.mean(ok_w ** 2))))
    print(f"[{'VERIFY PASS' if ok else 'VERIFY FAIL'}] Toy 11: |H(250)|={h(250):.2f}, |H(500)|={h(500):.2f}, depth={depth_db:.2f}dB, 250Hz_notch_att={np.sqrt(np.mean(comb[d_s:]**2))/np.sqrt(np.mean(sp[d_s:]**2)):.3f}")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Toy 11: Over-SE hollow distortion & 2ms comb-filter metallic barrel.")
    ap.add_argument("--in", dest="in_wav", default=None); ap.add_argument("--out", default=str(Path(tempfile.gettempdir()) / "omni_toys" / "toy11"))
    ap.add_argument("--student", action="store_true", help="Hook ch15 todo_e15_12_comb_filter_metrics.")
    ap.add_argument("--break", dest="break_mode", nargs="?", const="comb_2ms", default=None, help=f"Break mode {BREAK_MODES}.")
    ap.add_argument("--verify", action="store_true", help="Run non-circular mathematical/physical self-verification.")
    args = ap.parse_args()
    if args.verify: return verify()
    if args.break_mode and args.break_mode not in BREAK_MODES and args.break_mode != "default":
        print(f"[ERROR] Unknown --break {args.break_mode!r}; expected one of {BREAK_MODES}", file=sys.stderr); return 2
    root = Path(__file__).resolve().parents[2]
    speech, s_src = load_wav(([Path(args.in_wav)] if args.in_wav else []) + [root / "assets/audio/v2/hero/hero_zh_cafe_clean_3200ms.wav", root / "assets/audio/real_voice/downloaded/zh_female_clean.wav"], "speech")
    noise, n_src = load_wav([root / "assets/audio/real_voice/downloaded/env_cafe_babble_real.wav"], "noise")
    n = min(len(speech), len(noise)); speech, noise = speech[:n], noise[:n]
    noise = noise * (np.sqrt(np.mean(speech ** 2)) / max(np.sqrt(np.mean(noise ** 2)), 1e-9)) * (10.0 ** (-5.0 / 20.0))
    noisy = speech + noise; over_se, ok_wiener = spec_se(noisy, noise, 3.4, 0.01), spec_se(noisy, noise, 1.0, 0.18)
    d_s = int(round(0.002 * SR)); comb_2ms = 0.55 * (speech + 0.88 * np.concatenate([np.zeros(d_s), speech[:-d_s]]))
    st_msg = ""
    if args.student:
        if (root / "codes/chapters").is_dir() and str(root) not in sys.path: sys.path.insert(0, str(root))
        try:
            res = importlib.import_module("codes.chapters.ch15.student.stubs").todo_e15_12_comb_filter_metrics(2.0, 1.0, 0.88)
            ok = abs(float(res["first_notch_hz"]) - 250.0) < 1.0
            st_msg = f"[GREEN STUDENT PASS] E18-12 梳状滤波指标验收通过 (首陷波={res['first_notch_hz']} Hz)！" if ok else "[RED STUDENT CHECK] E18-12 指标不符，运行 omni_lab.py check E18-12。"
        except NotImplementedError:
            st_msg = "[STUDENT TODO] 未实现 codes/chapters/ch15/student/stubs.py::todo_e15_12_comb_filter_metrics (E18-12)；先听 2ms 金属腔与过度降噪，填完后运行 python3 scripts/omni_lab.py check E18-12。"
        except ImportError:
            st_msg = "[STANDALONE] 脱离仓库运行，跳过 student 校验。"
    tracks = {"01_noisy_cafe": noisy, "02_collapse_over_se_hollow": over_se, "03_collapse_2ms_comb_metallic": comb_2ms, "04_ok_aligned_wiener": ok_wiener}
    gain = save_group(Path(args.out), tracks); f = np.linspace(300.0, 4000.0, 36)
    h_db = 20.0 * np.log10(np.maximum(np.abs(1.0 + 0.88 * np.exp(-2j * np.pi * f * 0.002)), 1e-6))
    depth = float(h_db.max() - h_db.min())
    c_bar = "".join(BARS[int(np.clip((v - h_db.min()) / max(depth, 1e-9) * 7, 0, 7))] for v in h_db)
    print(f"=== Toy 11: 过度降噪空洞失真 + 2ms 双麦梳状滤波金属腔 (src={s_src}+{n_src}, gain={20*np.log10(gain):+.1f} dB) ===")
    if args.break_mode:
        bm = "comb_2ms" if args.break_mode == "default" else args.break_mode
        print(f"  [BREAK MODE: {bm}] 2ms梳状峰谷差={depth:.1f}dB(首陷波250Hz) / 过度谱减alpha=3.4截断致发空")
    print(f"  2ms 梳状频响 |{c_bar}| 峰谷差={depth:4.1f} dB (首陷波250Hz) [RED COLLAPSE] | 柔和维纳 floor=0.18 [GREEN OK]")
    if st_msg: print(f"  {st_msg}")
    print(f"  WAV输出: {args.out} (共 {len(tracks)} 段，-18 dBFS 共享增益)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
