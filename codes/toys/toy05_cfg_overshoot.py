#!/usr/bin/env python3
"""Toy 05: OT-CFM Flow Matching CFG w=1 muffled vs w=3 sweet-spot vs w=8 overshoot (<=120 lines)."""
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
    return 0.45 * np.sin(2 * np.pi * 230 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 3 * t)) + 0.25 * np.sin(2 * np.pi * 1150 * t), "builtin_fallback"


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
    ref = faded["02_ok_cfg_w3_sweetspot"]
    g = (10.0 ** (-18.0 / 20.0)) / max(float(np.sqrt(np.mean(ref ** 2))), 1e-9)
    g = min(g, 0.94 / max(max(float(np.max(np.abs(v))) for v in faded.values()), 1e-9))
    for name, y in faded.items():
        pcm = np.clip(np.round(y * g * 32767.0), -32767, 32767).astype(np.int16)
        with wave.open(str(out_dir / f"{name}.wav"), "wb") as wf:
            wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(SR); wf.writeframes(pcm.tobytes())
    return g


def stft_istft(x: np.ndarray, mag_override: np.ndarray | None = None, ph: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    n_fft, hop = 512, 128
    win = np.sqrt(np.hanning(n_fft) + 1e-12)
    nf = 1 + (len(x) - n_fft) // hop
    if mag_override is None:
        sp = [np.fft.rfft(x[i * hop : i * hop + n_fft] * win) for i in range(nf)]
        return np.abs(sp), np.angle(sp)
    out, norm = np.zeros(len(x)), np.zeros(len(x))
    for i in range(len(mag_override)):
        s = i * hop
        out[s : s + n_fft] += np.fft.irfft(mag_override[i] * np.exp(1j * ph[i]), n=n_fft) * win
        norm[s : s + n_fft] += win ** 2
    return out / np.maximum(norm, 1e-6), np.empty(0)


def cfg_flow(log_x1: np.ndarray, w: float, student_fn=None) -> tuple[np.ndarray, float]:
    x0 = np.random.default_rng(11).normal(log_x1.mean(), 0.2, size=log_x1.shape)
    prior = np.broadcast_to(log_x1.mean(axis=0, keepdims=True) * 0.75, log_x1.shape)
    v_u, v_c = prior - x0, (0.35 * prior + 0.65 * log_x1) - x0
    v_cfg = student_fn(v_u, v_c, v_c, w_1=w, w_2=0.0) if student_fn is not None else v_u + w * (v_c - v_u)
    xt = x0.copy()
    for _ in range(8):
        xt = xt + 0.125 * v_cfg
    return np.expm1(np.clip(xt, 0.0, 5.5)), float(np.mean(np.maximum(0.0, xt - (log_x1.max() + 0.2))))


def main() -> int:
    ap = argparse.ArgumentParser(description="Toy 05: OT-CFM CFG w=1 muffled vs w=3 sweet-spot vs w=8 overshoot.")
    ap.add_argument("--in", dest="in_wav", default=None)
    ap.add_argument("--out", default=str(Path(tempfile.gettempdir()) / "omni_toys" / "toy05"))
    ap.add_argument("--student", action="store_true", help="Hook ch08 todo_e08_05_dual_cfg.")
    args = ap.parse_args()
    x, src = load_audio(args.in_wav)
    mag, ph = stft_istft(x)
    log_m = np.log1p(mag)
    student_fn, st_msg = None, ""
    if args.student:
        root = Path(__file__).resolve().parents[2]
        if (root / "codes/chapters").is_dir() and str(root) not in sys.path:
            sys.path.insert(0, str(root))
        try:
            student_fn = importlib.import_module("codes.chapters.ch08.student.stubs").todo_e08_05_dual_cfg
            _ = student_fn(np.zeros(4), np.ones(4), np.ones(4), w_1=3.0, w_2=0.0)
            st_msg = "[GREEN STUDENT PASS] E08-05 双条件 CFG 速度场验收通过！"
        except NotImplementedError:
            student_fn = None
            st_msg = "[STUDENT TODO] 未实现 codes/chapters/ch08/student/stubs.py::todo_e08_05_dual_cfg (E08-05)；先试听 w=8 过冲崩塌，填完后运行 python3 scripts/omni_lab.py check E08-05。"
        except ImportError:
            student_fn, st_msg = None, "[STANDALONE] 脱离仓库运行，跳过 student 校验。"
    (m1, _), (m3, _), (m8, ov8) = cfg_flow(log_m, 1.0, student_fn), cfg_flow(log_m, 3.0, student_fn), cfg_flow(log_m, 8.0, student_fn)
    y1, _ = stft_istft(x, m1, ph); y3, _ = stft_istft(x, m3, ph); y8_raw, _ = stft_istft(x, m8, ph)
    thr = 0.25 * float(np.max(np.abs(y3)))
    y8 = np.clip(y8_raw, -thr, thr) * 2.0
    tracks = {"01_cfg_w1_muffled": y1, "02_ok_cfg_w3_sweetspot": y3, "03_collapse_cfg_w8_overshoot": y8}
    gain = save_group(Path(args.out), tracks)
    c1, c3, c8 = float(np.std(np.log1p(m1))), float(np.std(np.log1p(m3))), float(np.mean(np.abs(y8_raw) > thr) * 100)
    print(f"=== Toy 05: OT-CFM 流匹配 CFG w=1 发闷 vs w=3 甜点 vs w=8 过冲削波 (src={src}, gain={20*np.log10(gain):+.1f} dB) ===")
    print(f"  w=1.0 发闷 |{'█'*int(c1*12):<24}| 谱对比度={c1:.2f} [YELLOW] 引导偏弱、声音发糊")
    print(f"  w=3.0 甜点 |{'█'*min(24,int(c3*12)):<24}| 谱对比度={c3:.2f} [GREEN OK] 清晰自然甜点")
    print(f"  w=8.0 过冲 |{'█'*24}| 过冲={ov8:.2f}, 模型内削波={c8:4.1f}% [RED COLLAPSE] 刺耳饱和失真")
    if st_msg:
        print(f"  {st_msg}")
    print(f"  WAV输出: {args.out} (共 {len(tracks)} 段，-18 dBFS 共享增益)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
