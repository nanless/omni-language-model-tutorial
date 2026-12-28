#!/usr/bin/env python3
"""Toy 15: Audio-Zoom 12.5Hz miss vs 100Hz transient resolve & MGRD counterfactual mute gate (<=118 lines)."""
from __future__ import annotations
import argparse, sys, tempfile, wave
from pathlib import Path
import numpy as np

SR, BARS, BREAK_MODES = 16000, "▁▂▃▄▅▆▇█", ("no_zoom", "no_mgrd_gate")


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
            return x[: int(2.6 * SR)], p.name
    t = np.arange(int(2.4 * SR)) / SR
    return 0.30 * np.sin(2 * np.pi * 220 * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 2.5 * t)), "builtin_voice"


def save_group(out_dir: Path, tracks: dict[str, np.ndarray]) -> float:
    out_dir.mkdir(parents=True, exist_ok=True)
    fade, faded = int(0.015 * SR), {}
    for k, v in tracks.items():
        y, n = np.array(v, dtype=np.float64, copy=True), min(fade, len(v) // 2)
        if n > 0: r = np.sin(np.linspace(0.0, np.pi / 2.0, n)) ** 2; y[:n] *= r; y[-n:] *= r[::-1]
        faded[k] = y
    g = min((10.0 ** (-18.0 / 20.0)) / max(float(np.sqrt(np.mean(faded["02_zoom_100hz_resolved"] ** 2))), 1e-9), 0.94 / max(max(float(np.max(np.abs(v))) for v in faded.values()), 1e-9))
    for name, y in faded.items():
        pcm = np.clip(np.round(y * g * 32767.0), -32767, 32767).astype(np.int16)
        with wave.open(str(out_dir / f"{name}.wav"), "wb") as wf:
            wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(SR); wf.writeframes(pcm.tobytes())
    return g


def inject_transient(x: np.ndarray, t0_s: float = 1.24, dur_ms: float = 14.0) -> tuple[np.ndarray, int, int]:
    y = x.copy(); s0 = min(max(int(t0_s * SR), int(0.3 * SR)), max(int(0.3 * SR), len(x) - int(0.3 * SR)))
    n_p = int(round(dur_ms * 1e-3 * SR)); t_p = np.arange(n_p) / SR
    pulse = 0.24 * np.hanning(n_p) * np.sin(2 * np.pi * 4200.0 * t_p)
    y[s0 : s0 + n_p] += pulse
    return y, s0, n_p


def hf_energy_peak_ratio(x: np.ndarray, frame_hz: float) -> float:
    hf = np.fft.irfft(np.fft.rfft(x) * (np.fft.rfftfreq(len(x), 1.0 / SR) >= 3500.0), n=len(x))
    w = max(1, int(round(SR / frame_hz))); nf = len(hf) // w
    fe = np.mean(hf[: nf * w].reshape(nf, w) ** 2, axis=1)
    med = max(float(np.median(fe)), 1e-9)
    return float(np.max(fe) / med)


def mgrd_reward(acc_audio: float, acc_muted: float, p_aud: float, p_muted: float, theta_g: float = 0.25) -> tuple[float, float, float]:
    """Counterfactual MGRD gate: zeroes reward whenever muted-audio shortcut still answers correctly."""
    gain = max(0.0, p_aud - p_muted)
    gate = 1.0 if (acc_muted < 0.5 and gain >= theta_g) else 0.0
    return acc_audio, acc_audio * gate, gain


def verify() -> int:
    t = np.arange(int(2.4 * SR)) / SR
    base = 0.28 * np.sin(2 * np.pi * 220 * t) + 0.03 * np.random.default_rng(15).normal(0, 1, len(t))
    sig, _, _ = inject_transient(base, t0_s=1.24, dur_ms=14.0)
    r_coarse, r_zoom = hf_energy_peak_ratio(sig, 12.5), hf_energy_peak_ratio(sig, 100.0)
    thresh = 10.0
    missed_12p5, hit_100 = (r_coarse < thresh), (r_zoom > thresh)
    r_raw_ok, r_mgrd_ok, _ = mgrd_reward(1.0, 0.0, 0.91, 0.22)
    r_raw_sc, r_mgrd_sc, _ = mgrd_reward(1.0, 1.0, 0.88, 0.86)
    ok = missed_12p5 and hit_100 and (r_raw_ok == 1.0 and r_mgrd_ok == 1.0) and (r_raw_sc == 1.0 and r_mgrd_sc == 0.0)
    print(f"[{'VERIFY PASS' if ok else 'VERIFY FAIL'}] Toy 15: 12.5Hz ratio={r_coarse:.2f}<{thresh} (miss), 100Hz ratio={r_zoom:.2f}>{thresh} (hit), MGRD shortcut={r_mgrd_sc:.1f} vs grounded={r_mgrd_ok:.1f}")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Toy 15: Audio-Zoom 12.5Hz vs 100Hz transient detection & MGRD RL gate.")
    ap.add_argument("--in", dest="in_wav", default=None); ap.add_argument("--out", default=str(Path(tempfile.gettempdir()) / "omni_toys" / "toy15"))
    ap.add_argument("--student", action="store_true", help="Print student practice hint for Ch07/Ch13 Audio-Zoom & MGRD.")
    ap.add_argument("--break", dest="break_mode", nargs="?", const="no_zoom", default=None, help=f"Break mode {BREAK_MODES}.")
    ap.add_argument("--verify", action="store_true", help="Run non-circular mathematical/physical self-verification.")
    args = ap.parse_args()
    if args.verify: return verify()
    if args.break_mode and args.break_mode not in BREAK_MODES and args.break_mode != "default":
        print(f"[ERROR] Unknown --break {args.break_mode!r}; expected one of {BREAK_MODES}", file=sys.stderr); return 2
    x_raw, src = load_audio(args.in_wav)
    sig_zoom, s0, n_p = inject_transient(x_raw, t0_s=min(1.24, len(x_raw) / SR * 0.5), dur_ms=14.0)
    # 12.5Hz (80ms) temporal pooling smears away the 14ms high-frequency transient
    y_coarse = np.fft.irfft(np.fft.rfft(sig_zoom) * (np.fft.rfftfreq(len(sig_zoom), 1.0 / SR) < 3200.0), n=len(sig_zoom))
    # Counterfactual mute masks the transient window (+/-160ms) to expose audio-blind text shortcuts
    y_muted = sig_zoom.copy(); m0, m1 = max(0, s0 - int(0.16 * SR)), min(len(y_muted), s0 + n_p + int(0.16 * SR))
    y_muted[m0:m1] *= 0.02
    r_12p5, r_100 = hf_energy_peak_ratio(sig_zoom, 12.5), hf_energy_peak_ratio(sig_zoom, 100.0)
    _, r_mgrd_ok, g_ok = mgrd_reward(1.0, 0.0, 0.91, 0.22)
    r_naive_sc, r_mgrd_sc, g_sc = mgrd_reward(1.0, 1.0, 0.88, 0.86)
    tracks = {"01_coarse_12p5hz_missed": y_coarse, "02_zoom_100hz_resolved": sig_zoom, "03_blind_shortcut_muted": y_muted}
    gain = save_group(Path(args.out), tracks)
    print(f"=== Toy 15: Audio-Zoom 12.5Hz 漏瞬态 vs 100Hz 检出 + MGRD 反事实遮音门控 (src={src}, gain={20*np.log10(gain):+.1f} dB) ===")
    if args.break_mode:
        bm = "no_zoom" if args.break_mode == "default" else args.break_mode
        print(f"  [BREAK MODE: {bm}] 12.5Hz 峰均比={r_12p5:.2f}(漏检) vs 100Hz={r_100:.2f}(检出) | 无MGRD门控给盲猜捷径奖={r_naive_sc:.1f}")
    print(f"  12.5Hz粗扫 (80ms窗) | 瞬态峰均比={r_12p5:5.2f} [RED MISS]  | 100Hz Audio-Zoom (10ms窗) | 峰均比={r_100:5.2f} [GREEN HIT]")
    print(f"  MGRD反事实门控      | 遮音仍答对捷径: R_naive={r_naive_sc:.1f} -> R_MGRD={r_mgrd_sc:.1f} (Δp={g_sc:.2f}) | 真声学轨迹: R_MGRD={r_mgrd_ok:.1f} (Δp={g_ok:.2f})")
    if args.student:
        print("  [STUDENT HINT] 对接 Ch07/Ch13 MGRD 与 Audio-Zoom：运行 python3 scripts/omni_lab.py run E13-06 核对声学锚定拒绝采样（或 check E13-01）。")
    print(f"  WAV输出: {args.out} (共 {len(tracks)} 段，-18 dBFS 共享增益)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
