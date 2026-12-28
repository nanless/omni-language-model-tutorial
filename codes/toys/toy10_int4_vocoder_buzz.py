#!/usr/bin/env python3
"""Toy 10: Vocoder outlier-channel per-tensor INT4 sibilant collapse vs per-channel/FP32 tail (<=118 lines)."""
from __future__ import annotations
import argparse, importlib, sys, tempfile, wave
from pathlib import Path
import numpy as np

SR, BREAK_MODES = 16000, ("per_tensor_int4",)


def load_audio(in_wav: str | None) -> tuple[np.ndarray, str]:
    root = Path(__file__).resolve().parents[2]
    for p in ([Path(in_wav)] if in_wav else []) + [root / "assets/audio/v2/scenes/broadcast_sibilant_zh.wav", root / "assets/audio/v2/hero/hero_zh_cafe_clean_3200ms.wav"]:
        if p.is_file():
            with wave.open(str(p), "rb") as wf:
                sr_in, ch = wf.getframerate(), wf.getnchannels()
                x = np.frombuffer(wf.readframes(wf.getnframes()), np.int16).astype(np.float64) / 32768.0
            x = x.reshape(-1, ch).mean(axis=1) if ch > 1 else x
            if sr_in != SR:
                x = np.interp(np.linspace(0, 1, int(round(len(x) * SR / sr_in)), endpoint=False), np.linspace(0, 1, len(x), endpoint=False), x)
            return x[: int(3.2 * SR)], p.name
    t = np.arange(int(2.4 * SR)) / SR
    fric = np.random.default_rng(3).normal(0, 0.14, len(t)) * (np.sin(2 * np.pi * 2.5 * t) > 0.5)
    return 0.45 * np.sin(2 * np.pi * 220 * t) + np.fft.irfft(np.fft.rfft(fric) * (np.fft.rfftfreq(len(t), 1.0 / SR) > 3000.0), n=len(t)), "builtin_sibilant"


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


def q_sym(a: np.ndarray, bits: int, axis: tuple[int, ...] | None = None) -> np.ndarray:
    qmax = (1 << (bits - 1)) - 1
    sc = np.maximum(np.max(np.abs(a), axis=axis, keepdims=(axis is not None)), 1e-12) / qmax
    return np.clip(np.round(a / sc), -qmax, qmax) * sc


def split_hf(x: np.ndarray, cutoff: float = 2800.0) -> tuple[np.ndarray, np.ndarray]:
    low = np.fft.irfft(np.fft.rfft(x) * (np.fft.rfftfreq(len(x), 1.0 / SR) <= cutoff), n=len(x))
    return low, x - low


def verify() -> int:
    sqnr = lambda a, b: float(10 * np.log10(np.mean(a ** 2) / max(np.mean((a - b) ** 2), 1e-12)))
    s_t = np.sin(2 * np.pi * 5 * np.linspace(0, 1, 8192, endpoint=False))
    sq8 = sqnr(s_t, q_sym(s_t, 8))
    w = np.random.default_rng(14).normal(0, 0.25, (32, 64)); w[0] *= 15.0
    qpt, qpc = q_sym(w, 4, None), q_sym(w, 4, (1,))
    gain_db = sqnr(w, qpc) - sqnr(w, qpt)
    zero_pct = float(np.mean(qpt[1:] == 0.0) * 100.0)
    ok = abs(sq8 - 49.92) < 0.5 and gain_db > 8.0 and zero_pct > 25.0
    print(f"[{'VERIFY PASS' if ok else 'VERIFY FAIL'}] Toy 10: sin_INT8={sq8:.2f}dB (theory 49.92dB), per_ch_gain=+{gain_db:.2f}dB, weak_ch_zero={zero_pct:.1f}%")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Toy 10: Vocoder per-tensor INT4 sibilant collapse vs per-channel/FP32 tail.")
    ap.add_argument("--in", dest="in_wav", default=None); ap.add_argument("--out", default=str(Path(tempfile.gettempdir()) / "omni_toys" / "toy10"))
    ap.add_argument("--student", action="store_true", help="Hook ch13 todo_e13_07_hetero_quant_sqnr.")
    ap.add_argument("--break", dest="break_mode", nargs="?", const="per_tensor_int4", default=None, help=f"Break mode {BREAK_MODES}.")
    ap.add_argument("--verify", action="store_true", help="Run non-circular mathematical/physical self-verification.")
    args = ap.parse_args()
    if args.verify: return verify()
    if args.break_mode and args.break_mode not in BREAK_MODES and args.break_mode != "default":
        print(f"[ERROR] Unknown --break {args.break_mode!r}; expected one of {BREAK_MODES}", file=sys.stderr); return 2
    x, src = load_audio(args.in_wav); n_fft, hop = 256, 64; win = np.sqrt(np.hanning(n_fft) + 1e-12); nf = 1 + (len(x) - n_fft) // hop
    sp = np.array([np.fft.rfft(x[i * hop : i * hop + n_fft] * win) for i in range(nf)])
    xc, hf_mask = np.stack([sp.real, sp.imag], axis=-1), np.fft.rfftfreq(n_fft, 1.0 / SR) > 2800.0
    q_pt, q_pc = q_sym(xc, 4, axis=None), q_sym(xc, 4, axis=(0, 2)); q_mix = q_pc.copy(); q_mix[:, hf_mask, :] = xc[:, hf_mask, :]
    def istft(q: np.ndarray) -> np.ndarray:
        out, norm, z = np.zeros(len(x)), np.zeros(len(x)), q[..., 0] + 1j * q[..., 1]
        for i in range(nf): s = i * hop; out[s : s + n_fft] += np.fft.irfft(z[i], n=n_fft) * win; norm[s : s + n_fft] += win ** 2
        return out / np.maximum(norm, 1e-6)
    y_pt, y_pc, y_mix = istft(q_pt), istft(q_pc), istft(q_mix)
    _, hf0 = split_hf(x); _, hf_pt = split_hf(y_pt); _, hf_pc = split_hf(y_pc); _, hf_mix = split_hf(y_mix)
    zero_pct, st_msg = float(np.mean(q_pt[:, hf_mask, :] == 0.0) * 100.0), ""
    if args.student:
        root = Path(__file__).resolve().parents[2]
        if (root / "codes/chapters").is_dir() and str(root) not in sys.path: sys.path.insert(0, str(root))
        try:
            s_t = np.sin(2 * np.pi * 5 * np.linspace(0, 1, 4096, endpoint=False))
            w = np.random.default_rng(14).normal(0, 0.25, (32, 64)); w[0] *= 15.0
            res = importlib.import_module("codes.chapters.ch13.student.stubs").todo_e13_07_hetero_quant_sqnr(s_t, np.maximum(0.0, s_t[:2048]), w, bits_low=4)
            ok = abs(res["sin_int8_pcm_theory_db"] - 49.93) < 0.05 and res["sin_int4_sqnr_db"] > 20.0 and res["relu_int4_asym_sqnr_db"] > res["relu_int4_sym_sqnr_db"] + 4.0 and res["per_channel_gain_db"] > 5.0
            st_msg = f"[GREEN STUDENT PASS] E14-07 异构量化验收通过 (逐通道增益=+{res['per_channel_gain_db']:.2f} dB)！" if ok else "[RED STUDENT CHECK] E14-07 指标异常，运行 omni_lab.py check E14-07。"
        except NotImplementedError:
            st_msg = "[STUDENT TODO] 未实现 codes/chapters/ch13/student/stubs.py::todo_e13_07_hetero_quant_sqnr (E14-07)；填完后运行 python3 scripts/omni_lab.py check E14-07。"
        except ImportError:
            st_msg = "[STANDALONE] 脱离仓库运行，跳过 student 校验。"
    tracks = {"01_ref_fp32": x, "02_collapse_per_tensor_int4": y_pt, "03_ok_per_channel_int4": y_pc, "04_ok_per_channel_fp32_tail": y_mix}
    gain = save_group(Path(args.out), tracks)
    sqnr = lambda a, b: float(10 * np.log10(np.mean(a ** 2) / max(np.mean((a - b) ** 2), 1e-12)))
    print(f"=== Toy 10: 声码器离群通道逐张量 INT4 擦音归零 vs 逐通道/FP32 尾层 (src={src}, gain={20*np.log10(gain):+.1f} dB) ===")
    if args.break_mode: print(f"  [BREAK MODE: per_tensor_int4] 离群低频撑大步长致 >2.8kHz 擦音归零率={zero_pct:.1f}% (SQNR={sqnr(hf0,hf_pt):+.1f}dB)")
    print(f"  逐张量INT4 | 全带={sqnr(x,y_pt):5.1f} dB, >2.8kHz={sqnr(hf0,hf_pt):+5.1f} dB, 归零={zero_pct:4.1f}% [RED COLLAPSE]")
    print(f"  逐通道INT4 | 全带={sqnr(x,y_pc):5.1f} dB, >2.8kHz={sqnr(hf0,hf_pc):+5.1f} dB | +FP32尾层={sqnr(hf0,hf_mix):+5.1f} dB [GREEN OK]")
    if st_msg: print(f"  {st_msg}")
    print(f"  WAV输出: {args.out} (共 {len(tracks)} 段，-18 dBFS 共享增益)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
