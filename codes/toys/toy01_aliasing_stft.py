#!/usr/bin/env python3
"""Toy 01: Aliasing ghost tones & STFT 4ms vs 32ms vs 128ms uncertainty tradeoff (<=118 lines)."""
from __future__ import annotations
import argparse, importlib, sys, tempfile, wave
from pathlib import Path
import numpy as np

SR, BARS, BREAK_MODES = 16000, "▁▂▃▄▅▆▇█", ("aliasing", "stft_128ms", "stft_4ms")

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
    return 0.5 * (1.0 + np.sin(2 * np.pi * 2.5 * t)) * (0.5 * np.sin(2 * np.pi * 220 * t) + 0.3 * np.sin(2 * np.pi * 660 * t) + 0.2 * np.sin(2 * np.pi * 3200 * t)), "builtin_fallback"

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

def stft_sparse(x: np.ndarray, n_fft: int, hop: int, keep_ratio: float = 1.0) -> np.ndarray:
    win, xp = np.sqrt(np.hanning(n_fft) + 1e-12), np.pad(x, (n_fft, n_fft))
    out, norm, k_keep = np.zeros(len(xp)), np.zeros(len(xp)), max(1, int(round((n_fft // 2 + 1) * keep_ratio)))
    for s in range(0, len(xp) - n_fft + 1, hop):
        sp = np.fft.rfft(xp[s : s + n_fft] * win)
        if keep_ratio < 1.0:
            idx = np.argpartition(np.abs(sp), -k_keep)[-k_keep:]; sp_q = np.zeros_like(sp); sp_q[idx] = sp[idx]; sp = sp_q
        out[s : s + n_fft] += np.fft.irfft(sp, n=n_fft) * win; norm[s : s + n_fft] += win ** 2
    return (out / np.maximum(norm, 1e-6))[n_fft : n_fft + len(x)]

def ascii_spec(x: np.ndarray, bins: int = 32) -> str:
    mag = np.log1p(np.abs(np.fft.rfft(x * np.hanning(len(x)))))
    grp = mag[: (len(mag) // bins) * bins].reshape(bins, -1).mean(axis=1)
    return "".join(BARS[i] for i in np.clip(((grp - grp.min()) / max(grp.max() - grp.min(), 1e-9) * 7).astype(int), 0, 7))

def verify() -> int:
    t = np.arange(SR) / SR; decim = np.sin(2 * np.pi * 6000.0 * t)[::4]
    f_alias = float(np.fft.rfftfreq(len(decim), 4.0 / SR)[int(np.argmax(np.abs(np.fft.rfft(decim * np.hanning(len(decim))))))])
    sig = 0.5 * np.sin(2 * np.pi * 300 * t) + 0.3 * np.sin(2 * np.pi * 1200 * t)
    wola = stft_sparse(sig, 400, 200, 1.0)
    wola_snr = float(10 * np.log10(np.mean(sig ** 2) / max(np.mean((wola - sig) ** 2), 1e-18)))
    imp = np.zeros(SR // 2); imp[SR // 4 : SR // 4 + 80] = 1.0
    sm_128, sm_4 = stft_sparse(imp, 2048, 1024, 0.06), stft_sparse(imp, 64, 32, 0.06)
    pre_128, pre_4 = float(np.sqrt(np.mean(sm_128[SR // 4 - 800 : SR // 4 - 40] ** 2))), float(np.sqrt(np.mean(sm_4[SR // 4 - 800 : SR // 4 - 40] ** 2)))
    ok = abs(f_alias - 2000.0) < 2.0 and wola_snr > 100.0 and pre_128 > pre_4 * 5.0
    print(f"[{'VERIFY PASS' if ok else 'VERIFY FAIL'}] Toy 01: alias_peak={f_alias:.1f}Hz (exp 2000Hz), WOLA_SNR={wola_snr:.1f}dB, pre_smear 128ms={pre_128:.4f} > 4ms={pre_4:.4f}")
    return 0 if ok else 1

def check_student() -> str:
    root = Path(__file__).resolve().parents[2]
    if (root / "codes/chapters").is_dir() and str(root) not in sys.path: sys.path.insert(0, str(root))
    try:
        env = importlib.import_module("codes.chapters.ch00.student.stubs").todo_e00_04_wola_envelope(np.sqrt(np.hanning(400)), 12, 200)
        ok = isinstance(env, np.ndarray) and env.shape == (11 * 200 - 400,) and np.allclose(env, 1.0, atol=1e-3)
        return "[GREEN STUDENT PASS] E00-04 WOLA 包络恒定，已用你的窗叠方案验证无失真重建！" if ok else "[RED STUDENT CHECK] E00-04 返回值与平稳包络不一致，运行 omni_lab.py check E00-04。"
    except NotImplementedError:
        return "[STUDENT TODO] 未实现 codes/chapters/ch00/student/stubs.py::todo_e00_04_wola_envelope (E00-04)；先试听崩塌音，填完后运行 python3 scripts/omni_lab.py check E00-04。"
    except ImportError:
        return "[STANDALONE] 脱离仓库运行，跳过仓内 student stubs 校验。"

def main() -> int:
    ap = argparse.ArgumentParser(description="Toy 01: Aliasing ghost tones & STFT 4ms vs 32ms vs 128ms tradeoff.")
    ap.add_argument("--in", dest="in_wav", default=None); ap.add_argument("--out", default=str(Path(tempfile.gettempdir()) / "omni_toys" / "toy01"))
    ap.add_argument("--student", action="store_true"); ap.add_argument("--verify", action="store_true")
    ap.add_argument("--break", dest="break_mode", nargs="?", const="aliasing", default=None)
    args = ap.parse_args()
    if args.verify: return verify()
    if args.break_mode and args.break_mode not in BREAK_MODES and args.break_mode != "default":
        print(f"[ERROR] Unknown --break {args.break_mode!r}; expected one of {BREAK_MODES}", file=sys.stderr); return 2
    x, src = load_audio(args.in_wav); t = np.arange(len(x)) / SR
    aliased = np.repeat((x + 0.18 * np.sin(2 * np.pi * (4800 * t + 700 * t * t)))[::4], 4)[: len(x)]
    blur_4ms, sweet_32ms = stft_sparse(x, 64, 32, 0.06), stft_sparse(x, 512, 256, 0.06)
    smear_128ms, wola_25ms = stft_sparse(x, 2048, 1024, 0.06), stft_sparse(x, 400, 200, 1.0)
    tracks = {"01_ref_clean": x, "02_collapse_aliasing": aliased, "03_collapse_stft_128ms_smear": smear_128ms, "04_collapse_stft_4ms_blur": blur_4ms, "05_ok_stft_32ms_sweetspot": sweet_32ms}
    gain = save_group(Path(args.out), tracks)
    snr = lambda y: float(10 * np.log10(np.mean(x ** 2) / max(np.mean((y - x) ** 2), 1e-12)))
    quiet = np.abs(x) < max(0.012, 0.08 * float(np.sqrt(np.mean(x ** 2))))
    qrms = lambda y: float(np.sqrt(np.mean(y[quiet] ** 2))) if np.any(quiet) else 0.0
    print(f"=== Toy 01: 混叠怪音 + STFT 4ms vs 32ms vs 128ms 时频测不准 (src={src}, gain={20*np.log10(gain):+.1f} dB) ===")
    if args.break_mode:
        bm = "aliasing" if args.break_mode == "default" else args.break_mode
        print(f"  [BREAK MODE: {bm}] 聚焦反例 -> aliasing SNR={snr(aliased):+.1f}dB, 128ms缝漏={qrms(smear_128ms):.4f}, 4ms频宽=250Hz")
    print(f"  Ref Clean  |{ascii_spec(x)}|\n  Aliasing   |{ascii_spec(aliased)}| [RED COLLAPSE] SNR={snr(aliased):+5.1f} dB")
    print(f"  STFT   4ms |{ascii_spec(blur_4ms)}| [YELLOW] SNR={snr(blur_4ms):+5.1f}dB | 32ms |{ascii_spec(sweet_32ms)}| [GREEN] SNR={snr(sweet_32ms):+5.1f}dB")
    print(f"  STFT 128ms |{ascii_spec(smear_128ms)}| [RED SMEAR] SNR={snr(smear_128ms):+5.1f}dB (缝漏={qrms(smear_128ms):.4f}) | WOLA={snr(wola_25ms):+.1f}dB")
    if args.student: print(f"  {check_student()}")
    print(f"  WAV输出: {args.out} (共 {len(tracks)} 段，-18 dBFS 共享增益)")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
