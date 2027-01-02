#!/usr/bin/env python3
"""Toy 15 [math_probe]: Audio-Zoom 12.5Hz vs 100Hz transient probe, CF-Gate & Step-Audio-R1 MGRD (<=118 lines)."""
from __future__ import annotations
import argparse, sys, tempfile, wave
from pathlib import Path
import numpy as np

SR, BREAK_MODES = 16000, ("no_zoom", "no_cf_gate")

def load_audio(in_wav: str | None) -> tuple[np.ndarray, str]:
    root = Path(__file__).resolve().parents[2]
    cands = ([Path(in_wav)] if in_wav else []) + [root / "assets/audio/real_voice/downloaded/zh_female_clean.wav", root / "assets/audio/real_voice/downloaded/en_female_clean.wav", root / "assets/audio/real_voice/rv_001_50.wav"]
    for p in cands:
        if p.is_file():
            with wave.open(str(p), "rb") as wf:
                sr_in, ch = wf.getframerate(), wf.getnchannels()
                x = np.frombuffer(wf.readframes(wf.getnframes()), np.int16).astype(np.float64) / 32768.0
            x = x.reshape(-1, ch).mean(axis=1) if ch > 1 else x
            if sr_in != SR: x = np.interp(np.linspace(0, 1, int(round(len(x) * SR / sr_in)), endpoint=False), np.linspace(0, 1, len(x), endpoint=False), x)
            return x[: int(2.6 * SR)], p.name
    t = np.arange(int(2.4 * SR)) / SR
    return 0.30 * np.sin(2 * np.pi * 220 * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 2.5 * t)), "builtin_voice"

def save_group(out_dir: Path, tracks: dict[str, np.ndarray]) -> float:
    out_dir.mkdir(parents=True, exist_ok=True); fade, faded = int(0.015 * SR), {}
    for k, v in tracks.items():
        y, n = np.array(v, dtype=np.float64, copy=True), min(fade, len(v) // 2)
        if n > 0: r = np.sin(np.linspace(0.0, np.pi / 2.0, n)) ** 2; y[:n] *= r; y[-n:] *= r[::-1]
        faded[k] = y
    g = min((10.0 ** (-18.0 / 20.0)) / max(float(np.sqrt(np.mean(faded["02_zoom_100hz_resolved"] ** 2))), 1e-9), 0.94 / max(max(float(np.max(np.abs(v))) for v in faded.values()), 1e-9))
    for name, y in faded.items():
        pcm = np.clip(np.round(y * g * 32767.0), -32767, 32767).astype(np.int16)
        with wave.open(str(out_dir / f"{name}.wav"), "wb") as wf: wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(SR); wf.writeframes(pcm.tobytes())
    return g

def inject_transient(x: np.ndarray, t0_s: float = 1.24, dur_ms: float = 14.0) -> tuple[np.ndarray, int, int]:
    y = x.copy(); s0 = min(max(int(t0_s * SR), int(0.3 * SR)), max(int(0.3 * SR), len(x) - int(0.3 * SR)))
    n_p = int(round(dur_ms * 1e-3 * SR)); t_p = np.arange(n_p) / SR
    y[s0 : s0 + n_p] += 0.24 * np.hanning(n_p) * np.sin(2 * np.pi * 4200.0 * t_p)
    return y, s0, n_p

def hf_energy_peak_ratio(x: np.ndarray, frame_hz: float) -> float:
    hf = np.fft.irfft(np.fft.rfft(x) * (np.fft.rfftfreq(len(x), 1.0 / SR) >= 3500.0), n=len(x))
    w = max(1, int(round(SR / frame_hz))); nf = len(hf) // w
    fe = np.mean(hf[: nf * w].reshape(nf, w) ** 2, axis=1)
    return float(np.max(fe) / max(float(np.median(fe)), 1e-9))

def cf_gate_reward(acc_audio: float, acc_muted: float, p_aud: float, p_muted: float, theta_grd: float = 0.50, theta_delta_p: float = 0.25) -> tuple[float, float, float, float]:
    """Engineering CF-Gate (theta_grd=0.50, theta_delta_p=0.25): blocks audio-blind text shortcuts."""
    grd = float(np.clip((acc_audio - acc_muted) / max(acc_audio, 1e-6), 0.0, 1.0)) if acc_audio > 1e-6 else 0.0
    delta_p = max(0.0, p_aud - p_muted)
    gate = 1.0 if (grd >= theta_grd and delta_p >= theta_delta_p) else 0.0
    return acc_audio, acc_audio * gate, grd, delta_p

mgrd_reward = cf_gate_reward

def step_audio_r1_mgrd(pass_at_8: int, acc: float, fmt: float) -> tuple[bool, float]:
    """True Step-Audio-R1 (2511.15848) MGRD: pass@8 in [3, 6] + composite reward 0.8*Acc + 0.2*Fmt."""
    return (3 <= int(pass_at_8) <= 6), float(0.8 * acc + 0.2 * fmt)

def verify() -> int:
    t = np.arange(int(2.4 * SR)) / SR
    base = 0.28 * np.sin(2 * np.pi * 220 * t) + 0.03 * np.random.default_rng(15).normal(0, 1, len(t))
    sig, _, _ = inject_transient(base, t0_s=1.24, dur_ms=14.0)
    r_coarse, r_zoom, thresh = hf_energy_peak_ratio(sig, 12.5), hf_energy_peak_ratio(sig, 100.0), 10.0
    r_raw_ok, r_cf_ok, grd_ok, dp_ok = cf_gate_reward(1.0, 0.10, 0.91, 0.22)
    r_raw_sc, r_cf_sc, grd_sc, dp_sc = cf_gate_reward(1.0, 0.95, 0.88, 0.86)
    k_mid, rw_mid = step_audio_r1_mgrd(4, 1.0, 1.0); k_easy, rw_fmt = step_audio_r1_mgrd(8, 0.0, 1.0)
    ok = (r_coarse < thresh < r_zoom and r_raw_ok == 1.0 and r_cf_ok == 1.0 and grd_ok >= 0.50 and dp_ok >= 0.25
          and r_raw_sc == 1.0 and r_cf_sc == 0.0 and grd_sc < 0.50 and dp_sc < 0.25
          and k_mid and not k_easy and abs(rw_mid - 1.0) < 1e-12 and abs(rw_fmt - 0.2) < 1e-12)
    print(f"[{'VERIFY PASS' if ok else 'VERIFY FAIL'}] Toy 15 [math_probe]: 12.5Hz={r_coarse:.2f}<{thresh}<100Hz={r_zoom:.2f}, CF-Gate(sc={r_cf_sc:.1f},ok={r_cf_ok:.1f}), Step-Audio-R1 MGRD(p@8=4:{k_mid},p@8=8:{k_easy},R={rw_mid:.1f}/{rw_fmt:.1f})")
    return 0 if ok else 1

def main() -> int:
    ap = argparse.ArgumentParser(description="Toy 15 [math_probe]: Audio-Zoom 12.5Hz vs 100Hz probe, CF-Gate & Step-Audio-R1 MGRD.")
    ap.add_argument("--in", dest="in_wav", default=None); ap.add_argument("--out", default=str(Path(tempfile.gettempdir()) / "omni_toys" / "toy15"))
    ap.add_argument("--student", action="store_true"); ap.add_argument("--verify", action="store_true")
    ap.add_argument("--break", dest="break_mode", nargs="?", const="no_zoom", default=None)
    args = ap.parse_args()
    if args.verify: return verify()
    if args.break_mode and args.break_mode not in BREAK_MODES and args.break_mode not in ("default", "no_mgrd_gate"):
        print(f"[ERROR] Unknown --break {args.break_mode!r}; expected one of {BREAK_MODES}", file=sys.stderr); return 2
    x_raw, src = load_audio(args.in_wav)
    sig_zoom, s0, n_p = inject_transient(x_raw, t0_s=min(1.24, len(x_raw) / SR * 0.5), dur_ms=14.0)
    # [math_probe] <3200Hz FFT low-pass auditory probe (demonstrates HF transient loss; NOT neural model output)
    y_coarse = np.fft.irfft(np.fft.rfft(sig_zoom) * (np.fft.rfftfreq(len(sig_zoom), 1.0 / SR) < 3200.0), n=len(sig_zoom))
    y_muted = sig_zoom.copy(); m0, m1 = max(0, s0 - int(0.16 * SR)), min(len(y_muted), s0 + n_p + int(0.16 * SR)); y_muted[m0:m1] *= 0.02
    r_12p5, r_100 = hf_energy_peak_ratio(sig_zoom, 12.5), hf_energy_peak_ratio(sig_zoom, 100.0)
    _, r_cf_ok, grd_ok, dp_ok = cf_gate_reward(1.0, 0.10, 0.91, 0.22)
    r_naive_sc, r_cf_sc, grd_sc, dp_sc = cf_gate_reward(1.0, 0.95, 0.88, 0.86)
    keep4, rw4 = step_audio_r1_mgrd(4, 1.0, 1.0); keep8, _ = step_audio_r1_mgrd(8, 1.0, 1.0)
    tracks = {"01_coarse_12p5hz_missed": y_coarse, "02_zoom_100hz_resolved": sig_zoom, "03_blind_shortcut_muted": y_muted}
    gain = save_group(Path(args.out), tracks)
    print(f"=== Toy 15 [math_probe]: Audio-Zoom 12.5Hz vs 100Hz + 工程 CF-Gate vs Step-Audio-R1(2511.15848) MGRD (src={src}, gain={20*np.log10(gain):+.1f} dB) ===")
    if args.break_mode:
        bm = "no_zoom" if args.break_mode == "default" else args.break_mode
        print(f"  [BREAK MODE: {bm}] [math_probe] 12.5Hz 峰均比={r_12p5:.2f}(漏检) vs 100Hz={r_100:.2f}(检出) | 无CF-Gate放行捷径奖={r_naive_sc:.1f}")
    print(f"  12.5Hz粗扫 [math_probe <3200Hz低通对照] (80ms) | 峰均比={r_12p5:5.2f} [RED MISS] | 100Hz Audio-Zoom (10ms) | 峰均比={r_100:5.2f} [GREEN HIT]")
    print(f"  工程 CF-Gate (theta_grd=0.50, theta_delta_p=0.25) | 捷径: R={r_naive_sc:.1f}->{r_cf_sc:.1f} (grd={grd_sc:.2f},Δp={dp_sc:.2f}) | 真声学: R={r_cf_ok:.1f} (grd={grd_ok:.2f},Δp={dp_ok:.2f})")
    print(f"  原论文 MGRD (Step-Audio-R1, 2511.15848) | pass@8∈[3,6]: p@8=4->{keep4}, p@8=8->{keep8} | 0.8·Acc+0.2·Fmt={rw4:.1f}")
    print("  [math_probe 说明] 01_coarse_12p5hz_missed.wav 为 <3200Hz FFT 低通纯数学听觉对照轨，仅用于演示高频瞬态缺失，非神经模型输出。")
    if args.student: print("  [STUDENT HINT] 对接 Ch15/Ch26 Audio-Zoom、CF-Gate 与 Step-Audio-R1 MGRD：运行 python3 scripts/omni_lab.py run E13-06。")
    print(f"  WAV输出 [math_probe]: {args.out} (共 {len(tracks)} 段，-18 dBFS 共享增益；01 为 <3200Hz 低通对照)")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
