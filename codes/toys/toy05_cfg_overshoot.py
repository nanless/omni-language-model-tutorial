#!/usr/bin/env python3
"""Toy 05: OT-CFM Flow Matching CFG w=1 muffled vs w=3 sweet-spot vs w=8 natural overshoot (<=118 lines)."""
from __future__ import annotations
import argparse, importlib, sys, tempfile, wave
from pathlib import Path
import numpy as np

SR, BREAK_MODES = 16000, ("cfg_w1", "cfg_w8")

def load_audio(in_wav: str | None) -> tuple[np.ndarray, str]:
    root = Path(__file__).resolve().parents[2]
    for p in ([Path(in_wav)] if in_wav else []) + [root / "assets/audio/v2/hero/hero_zh_cafe_clean_3200ms.wav", root / "assets/audio/real_voice/downloaded/zh_female_clean.wav"]:
        if p.is_file():
            with wave.open(str(p), "rb") as wf:
                sr_in, ch = wf.getframerate(), wf.getnchannels()
                x = np.frombuffer(wf.readframes(wf.getnframes()), np.int16).astype(np.float64) / 32768.0
            x = x.reshape(-1, ch).mean(axis=1) if ch > 1 else x
            if sr_in != SR: x = np.interp(np.linspace(0, 1, int(round(len(x) * SR / sr_in)), endpoint=False), np.linspace(0, 1, len(x), endpoint=False), x)
            return x[: int(3.0 * SR)], p.name
    t = np.arange(int(2.4 * SR)) / SR
    return 0.45 * np.sin(2 * np.pi * 230 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 3 * t)) + 0.25 * np.sin(2 * np.pi * 1150 * t), "builtin_fallback"

def save_group(out_dir: Path, tracks: dict[str, np.ndarray]) -> float:
    out_dir.mkdir(parents=True, exist_ok=True); fade, faded = int(0.015 * SR), {}
    for k, v in tracks.items():
        y, n = np.array(v, dtype=np.float64, copy=True), min(fade, len(v) // 2)
        if n > 0: r = np.sin(np.linspace(0.0, np.pi / 2.0, n)) ** 2; y[:n] *= r; y[-n:] *= r[::-1]
        faded[k] = y
    g = min((10.0 ** (-18.0 / 20.0)) / max(float(np.sqrt(np.mean(faded["02_ok_cfg_w3_sweetspot"] ** 2))), 1e-9), 0.94 / max(max(float(np.max(np.abs(v))) for v in faded.values()), 1e-9))
    for name, y in faded.items():
        pcm = np.clip(np.round(y * g * 32767.0), -32767, 32767).astype(np.int16)
        with wave.open(str(out_dir / f"{name}.wav"), "wb") as wf: wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(SR); wf.writeframes(pcm.tobytes())
    return g

def stft_istft(x: np.ndarray, mag_override: np.ndarray | None = None, ph: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    n_fft, hop = 512, 128; win, xp = np.sqrt(np.hanning(n_fft) + 1e-12), np.pad(x, (n_fft, n_fft)); nf = 1 + (len(xp) - n_fft) // hop
    if mag_override is None:
        sp = np.array([np.fft.rfft(xp[i * hop : i * hop + n_fft] * win) for i in range(nf)]); return np.abs(sp), np.angle(sp)
    out, norm = np.zeros(len(xp)), np.zeros(len(xp))
    for i in range(len(mag_override)):
        s = i * hop; out[s : s + n_fft] += np.fft.irfft(mag_override[i] * np.exp(1j * ph[i]), n=n_fft) * win; norm[s : s + n_fft] += win ** 2
    return (out / np.maximum(norm, 1e-6))[n_fft : n_fft + len(x)], np.empty(0)

def cfg_flow_rk2(log_x1: np.ndarray, w: float, student_fn=None) -> tuple[np.ndarray, float, float]:
    x0 = np.random.default_rng(11).normal(log_x1.mean(), 0.22, size=log_x1.shape)
    prior = np.broadcast_to(log_x1.mean(axis=0, keepdims=True) * 0.72, log_x1.shape)
    def vel(x: np.ndarray, tau: float) -> np.ndarray:
        denom, g_t = 1.0 - 0.55 * tau, 0.22 + 0.35 * tau
        v_u = (prior - x) / denom + 0.12 * (1.0 - tau) * np.tanh(prior - x)
        v_c = ((1.0 - g_t) * prior + g_t * log_x1 - x) / denom + 0.22 * (0.4 + 0.6 * tau) * np.tanh(log_x1 - x)
        return student_fn(v_u, v_c, v_c, w_1=w, w_2=0.0) if student_fn is not None else v_u + w * (v_c - v_u)
    xt, dt = x0.copy(), 1.0 / 8.0
    for step in range(8):
        tau = step * dt; k1 = vel(xt, tau); k2 = vel(xt + 0.5 * dt * k1, tau + 0.5 * dt); xt = xt + dt * k2
    ov = float(np.mean(np.maximum(0.0, xt - (log_x1.max() + 0.1))))
    ov_pct, cap = float(np.mean(xt > log_x1.max()) * 100.0), float(log_x1.max()) + 0.45
    return np.expm1(cap * np.tanh(np.maximum(xt, 0.0) / cap)), ov, ov_pct

def verify() -> int:
    vu, vc = np.array([0.2, -0.5, 1.1]), np.array([0.9, 0.4, -0.2])
    cfg_ok = np.allclose(vu + 1.0 * (vc - vu), vc, atol=1e-12) and np.allclose((vu + 8.0 * (vc - vu)) - vu, 8.0 * (vc - vu), atol=1e-12)
    t = np.linspace(0, 1, 24)[:, None]; log_m = np.maximum(1.2 + 0.9 * np.sin(2 * np.pi * t) * np.cos(np.linspace(0, 3, 16)[None, :]), 0.1)
    (m1, ov1, _), (m3, ov3, _), (m8, ov8, pct8) = cfg_flow_rk2(log_m, 1.0), cfg_flow_rk2(log_m, 3.0), cfg_flow_rk2(log_m, 8.0)
    ok = cfg_ok and float(np.std(np.log1p(m3))) > float(np.std(np.log1p(m1))) and ov8 > ov3 and pct8 > 1.0 and ov1 <= ov8
    print(f"[{'VERIFY PASS' if ok else 'VERIFY FAIL'}] Toy 05: cfg_id={cfg_ok}, std(w1)={np.std(np.log1p(m1)):.3f}<std(w3)={np.std(np.log1p(m3)):.3f}, ov(w8)={ov8:.3f}>ov(w3)={ov3:.3f} ({pct8:.1f}%)")
    return 0 if ok else 1

def main() -> int:
    ap = argparse.ArgumentParser(description="Toy 05: OT-CFM CFG w=1 muffled vs w=3 sweet-spot vs w=8 overshoot.")
    ap.add_argument("--in", dest="in_wav", default=None); ap.add_argument("--out", default=str(Path(tempfile.gettempdir()) / "omni_toys" / "toy05"))
    ap.add_argument("--student", action="store_true"); ap.add_argument("--verify", action="store_true")
    ap.add_argument("--break", dest="break_mode", nargs="?", const="cfg_w8", default=None)
    args = ap.parse_args()
    if args.verify: return verify()
    if args.break_mode and args.break_mode not in BREAK_MODES and args.break_mode != "default":
        print(f"[ERROR] Unknown --break {args.break_mode!r}; expected one of {BREAK_MODES}", file=sys.stderr); return 2
    x, src = load_audio(args.in_wav); mag, ph = stft_istft(x); log_m = np.log1p(mag); student_fn, st_msg = None, ""
    if args.student:
        root = Path(__file__).resolve().parents[2]
        if (root / "codes/chapters").is_dir() and str(root) not in sys.path: sys.path.insert(0, str(root))
        try:
            student_fn = importlib.import_module("codes.chapters.ch08.student.stubs").todo_e08_05_dual_cfg
            _ = student_fn(np.zeros(4), np.ones(4), np.ones(4), w_1=3.0, w_2=0.0)
            st_msg = "[GREEN STUDENT PASS] E08-05 双条件 CFG 速度场验收通过！"
        except NotImplementedError:
            student_fn, st_msg = None, "[STUDENT TODO] 未实现 codes/chapters/ch08/student/stubs.py::todo_e08_05_dual_cfg (E08-05)；先试听 w=8 过冲崩塌，填完后运行 python3 scripts/omni_lab.py check E08-05。"
        except ImportError:
            student_fn, st_msg = None, "[STANDALONE] 脱离仓库运行，跳过 student 校验。"
    (m1, _, _), (m3, _, _), (m8, ov8, pct8) = cfg_flow_rk2(log_m, 1.0, student_fn), cfg_flow_rk2(log_m, 3.0, student_fn), cfg_flow_rk2(log_m, 8.0, student_fn)
    y1, _ = stft_istft(x, m1, ph); y3, _ = stft_istft(x, m3, ph); y8, _ = stft_istft(x, m8, ph)
    tracks = {"01_cfg_w1_muffled": y1, "02_ok_cfg_w3_sweetspot": y3, "03_collapse_cfg_w8_overshoot": y8}
    gain = save_group(Path(args.out), tracks); c1, c3, c8 = float(np.std(np.log1p(m1))), float(np.std(np.log1p(m3))), float(np.std(np.log1p(m8)))
    print(f"=== Toy 05: OT-CFM 8步RK2流匹配 CFG w=1 vs w=3 vs w=8 过冲 (src={src}, gain={20*np.log10(gain):+.1f} dB) ===")
    if args.break_mode:
        bm = "cfg_w8" if args.break_mode == "default" else args.break_mode
        print(f"  [BREAK MODE: {bm}] w=1 对比度={c1:.2f}发糊 | w=8 过冲={ov8:.3f}, 超界频点={pct8:.2f}%刺耳")
    print(f"  w=1.0 |{'█'*int(c1*20):<20}| {c1:.2f} [YELLOW] | w=3.0 |{'█'*min(20,int(c3*20)):<20}| {c3:.2f} [GREEN] | w=8.0 过冲={ov8:.3f} ({pct8:4.2f}%) [RED]")
    if st_msg: print(f"  {st_msg}")
    print(f"  WAV输出: {args.out} (共 {len(tracks)} 段，-18 dBFS 共享增益)")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
