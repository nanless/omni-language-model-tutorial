#!/usr/bin/env python3
"""Toy 10: Aggressive INT4 last-layer vocoder HF metallic buzz vs mixed-precision fricatives (<=120 lines)."""
from __future__ import annotations
import argparse, importlib, sys, tempfile, wave
from pathlib import Path
import numpy as np

SR = 16000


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
    fric = np.random.default_rng(3).normal(0, 0.15, len(t)) * (np.sin(2 * np.pi * 2.0 * t) > 0.6)
    return 0.4 * np.sin(2 * np.pi * 220 * t) + fric, "builtin_fallback"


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


def sym_quant(x: np.ndarray, bits: int) -> np.ndarray:
    qmax = (1 << (bits - 1)) - 1
    scale = max(float(np.max(np.abs(x))), 1e-9) / qmax
    return np.clip(np.round(x / scale), -qmax, qmax) * scale


def split_hf(x: np.ndarray, cutoff: float = 2800.0) -> tuple[np.ndarray, np.ndarray]:
    low = np.fft.irfft(np.fft.rfft(x) * (np.fft.rfftfreq(len(x), 1.0 / SR) <= cutoff), n=len(x))
    return low, x - low


def main() -> int:
    ap = argparse.ArgumentParser(description="Toy 10: Aggressive INT4 vocoder buzz vs mixed-precision fricatives.")
    ap.add_argument("--in", dest="in_wav", default=None)
    ap.add_argument("--out", default=str(Path(tempfile.gettempdir()) / "omni_toys" / "toy10"))
    ap.add_argument("--student", action="store_true", help="Hook ch13 todo_e13_07_hetero_quant_sqnr.")
    args = ap.parse_args()
    x, src = load_audio(args.in_wav)
    low, hf = split_hf(x)
    y_int4, y_mixed = sym_quant(x, 4), sym_quant(low, 4) + sym_quant(hf, 8)
    _, hf_int4 = split_hf(y_int4); _, hf_mixed = split_hf(y_mixed)
    st_msg = ""
    if args.student:
        root = Path(__file__).resolve().parents[2]
        if (root / "codes/chapters").is_dir() and str(root) not in sys.path:
            sys.path.insert(0, str(root))
        try:
            s_t = np.sin(2 * np.pi * 5 * np.linspace(0, 1, 4096, endpoint=False))
            res = importlib.import_module("codes.chapters.ch13.student.stubs").todo_e13_07_hetero_quant_sqnr(s_t, np.maximum(0.0, s_t), np.tile(np.array([[1.0], [10.0]]), (1, 16)), bits_low=4)
            ok = float(res["sin_int4_sqnr_db"]) > 20.0
            st_msg = f"[GREEN STUDENT PASS] E14-07 异构量化 SQNR 验收通过 (sin INT4={res['sin_int4_sqnr_db']:.1f} dB)！" if ok else "[RED STUDENT CHECK] E14-07 结果异常，运行 omni_lab.py check E14-07。"
        except NotImplementedError:
            st_msg = "[STUDENT TODO] 未实现 codes/chapters/ch13/student/stubs.py::todo_e13_07_hetero_quant_sqnr (E14-07)；先听末层 INT4 金属蜂鸣，填完后运行 python3 scripts/omni_lab.py check E14-07。"
        except ImportError:
            st_msg = "[STANDALONE] 脱离仓库运行，跳过 student 校验。"
    tracks = {"01_ref_fp32": x, "02_collapse_int4_lastlayer_buzz": y_int4, "03_ok_mixed_precision_fricatives": y_mixed}
    gain = save_group(Path(args.out), tracks)
    sqnr = lambda a, b: float(10 * np.log10(np.mean(a ** 2) / max(np.mean((a - b) ** 2), 1e-12)))
    s_bad, s_hf_bad, s_ok, s_hf_ok = sqnr(x, y_int4), sqnr(hf, hf_int4), sqnr(x, y_mixed), sqnr(hf, hf_mixed)
    print(f"=== Toy 10: 声码器末层激进 INT4 高频金属蜂鸣 vs 混合精度保擦音 (src={src}, gain={20*np.log10(gain):+.1f} dB) ===")
    print(f"  全层激进INT4 |{'█'*max(1,int(max(s_hf_bad,0)/2)):<24}| 全带={s_bad:5.1f} dB, >2.8kHz擦音={s_hf_bad:+5.1f} dB [RED COLLAPSE] 高频金属蜂鸣")
    print(f"  混合精度保尾 |{'█'*min(24,int(max(s_hf_ok,0)/2)):<24}| 全带={s_ok:5.1f} dB, >2.8kHz擦音={s_hf_ok:+5.1f} dB [GREEN OK]     擦音清脆干净")
    if st_msg:
        print(f"  {st_msg}")
    print(f"  WAV输出: {args.out} (共 {len(tracks)} 段，-18 dBFS 共享增益)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
