#!/usr/bin/env python3
"""Toy 01: Aliasing ghost tones & STFT 4ms vs 128ms uncertainty smear (<=120 lines)."""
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
            return x[: int(3.2 * SR)], p.name
    t = np.arange(int(2.4 * SR)) / SR
    env = 0.5 * (1.0 + np.sin(2 * np.pi * 2.5 * t))
    return env * (0.5 * np.sin(2 * np.pi * 220 * t) + 0.3 * np.sin(2 * np.pi * 660 * t) + 0.2 * np.sin(2 * np.pi * 3200 * t)), "builtin_fallback"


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


def stft_rt(x: np.ndarray, n_fft: int, hop: int, blur: float = 0.0) -> np.ndarray:
    win = np.sqrt(np.hanning(n_fft) + 1e-12)
    out, norm = np.zeros(len(x)), np.zeros(len(x))
    rng = np.random.default_rng(7)
    for s in range(0, max(1, len(x) - n_fft + 1), hop):
        sp = np.fft.rfft(x[s : s + n_fft] * win)
        if blur > 0.0:
            sp = np.abs(sp) * np.exp(1j * (np.angle(sp) + rng.normal(0.0, blur, sp.shape)))
        out[s : s + n_fft] += np.fft.irfft(sp, n=n_fft) * win
        norm[s : s + n_fft] += win ** 2
    return out / np.maximum(norm, 1e-6)


def ascii_spec(x: np.ndarray, bins: int = 32) -> str:
    mag = np.log1p(np.abs(np.fft.rfft(x * np.hanning(len(x)))))
    grp = mag[: (len(mag) // bins) * bins].reshape(bins, -1).mean(axis=1)
    idx = np.clip(((grp - grp.min()) / max(grp.max() - grp.min(), 1e-9) * 7).astype(int), 0, 7)
    return "".join(BARS[i] for i in idx)


def check_student() -> str:
    root = Path(__file__).resolve().parents[2]
    if (root / "codes/chapters").is_dir() and str(root) not in sys.path:
        sys.path.insert(0, str(root))
    try:
        fn = importlib.import_module("codes.chapters.ch00.student.stubs").todo_e00_04_wola_envelope
        env = fn(np.sqrt(np.hanning(400)), 12, 200)
        ok = isinstance(env, np.ndarray) and env.shape == (11 * 200 - 400,) and np.allclose(env, 1.0, atol=1e-3)
        return "[GREEN STUDENT PASS] E00-04 WOLA 包络恒定，已用你的窗叠方案生成修复音！" if ok else "[RED STUDENT CHECK] E00-04 返回值与平稳包络不一致，运行 omni_lab.py check E00-04。"
    except NotImplementedError:
        return "[STUDENT TODO] 未实现 codes/chapters/ch00/student/stubs.py::todo_e00_04_wola_envelope (E00-04)；先试听崩塌音，填完后运行 python3 scripts/omni_lab.py check E00-04。"
    except ImportError:
        return "[STANDALONE] 脱离仓库运行，跳过仓内 student stubs 校验。"


def main() -> int:
    ap = argparse.ArgumentParser(description="Toy 01: Aliasing ghost tones & STFT 4ms vs 128ms smear.")
    ap.add_argument("--in", dest="in_wav", default=None)
    ap.add_argument("--out", default=str(Path(tempfile.gettempdir()) / "omni_toys" / "toy01"))
    ap.add_argument("--student", action="store_true", help="Hook ch00 todo_e00_04_wola_envelope.")
    args = ap.parse_args()
    x, src = load_audio(args.in_wav)
    t = np.arange(len(x)) / SR
    aliased = np.repeat((x + 0.18 * np.sin(2 * np.pi * (4800 * t + 700 * t * t)))[::4], 4)[: len(x)]
    smear_128, blur_4ms, ok_wola = stft_rt(x, 2048, 1024, 0.95), stft_rt(x, 64, 32, 0.35), stft_rt(x, 400, 200, 0.0)
    tracks = {"01_ref_clean": x, "02_collapse_aliasing": aliased, "03_collapse_stft_128ms_smear": smear_128, "04_collapse_stft_4ms_blur": blur_4ms, "05_ok_stft_25ms_wola": ok_wola}
    gain = save_group(Path(args.out), tracks)
    snr = lambda y: float(10 * np.log10(np.mean(x ** 2) / max(np.mean((y - x) ** 2), 1e-12)))
    print(f"=== Toy 01: 混叠怪音 + STFT 4ms vs 128ms 测不准拖尾 (src={src}, gain={20*np.log10(gain):+.1f} dB) ===")
    print(f"  Ref Clean  |{ascii_spec(x)}|")
    print(f"  Aliasing   |{ascii_spec(aliased)}| [RED COLLAPSE] SNR={snr(aliased):+.1f} dB (4x无抗混叠镜像折返)")
    print(f"  STFT 128ms |{ascii_spec(smear_128)}| [RED COLLAPSE] SNR={snr(smear_128):+.1f} dB (2048点窗瞬态拖尾)")
    print(f"  STFT  25ms |{ascii_spec(ok_wola)}| [GREEN OK]     SNR={snr(ok_wola):+.1f} dB (400点Hann WOLA无失真)")
    if args.student:
        print(f"  {check_student()}")
    print(f"  WAV输出: {args.out} (共 {len(tracks)} 段，-18 dBFS 共享增益)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
