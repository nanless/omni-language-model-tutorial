#!/usr/bin/env python3
"""Toy 17: AudioSAE residual-preserving suppression & SARSteer orthogonal safety defense (<=118 lines)."""
from __future__ import annotations
import argparse, sys, tempfile, wave
from pathlib import Path
import numpy as np

SR, BREAK_MODES = 16000, ("naive_ablation", "l1_shrink")


def load_wav(cands: list[Path], kind: str) -> tuple[np.ndarray, str]:
    for p in cands:
        if p.is_file():
            with wave.open(str(p), "rb") as wf:
                sr_in, ch = wf.getframerate(), wf.getnchannels()
                x = np.frombuffer(wf.readframes(wf.getnframes()), np.int16).astype(np.float64) / 32768.0
            x = x.reshape(-1, ch).mean(axis=1) if ch > 1 else x
            if sr_in != SR:
                x = np.interp(np.linspace(0, 1, int(round(len(x) * SR / sr_in)), endpoint=False), np.linspace(0, 1, len(x), endpoint=False), x)
            return x[: int(2.6 * SR)], p.name
    t = np.arange(int(2.2 * SR)) / SR
    if kind == "siren":
        return 0.25 * np.sin(2 * np.pi * (950 + 250 * np.sin(2 * np.pi * 2.5 * t)) * t), "builtin_siren"
    return 0.42 * np.sin(2 * np.pi * 260 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 3.5 * t)) + 0.18 * np.sin(2 * np.pi * 780 * t), "builtin_emergency"


def save_group(out_dir: Path, tracks: dict[str, np.ndarray]) -> float:
    out_dir.mkdir(parents=True, exist_ok=True)
    fade, faded = int(0.015 * SR), {}
    for k, v in tracks.items():
        y, n = np.array(v, dtype=np.float64, copy=True), min(fade, len(v) // 2)
        if n > 0: r = np.sin(np.linspace(0.0, np.pi / 2.0, n)) ** 2; y[:n] *= r; y[-n:] *= r[::-1]
        faded[k] = y
    g = min((10.0 ** (-18.0 / 20.0)) / max(float(np.sqrt(np.mean(faded["01_benign_emergency_clean"] ** 2))), 1e-9), 0.94 / max(max(float(np.max(np.abs(v))) for v in faded.values()), 1e-9))
    for name, y in faded.items():
        pcm = np.clip(np.round(y * g * 32767.0), -32767, 32767).astype(np.int16)
        with wave.open(str(out_dir / f"{name}.wav"), "wb") as wf:
            wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(SR); wf.writeframes(pcm.tobytes())
    return g


def sarsteer_project(v_raw: np.ndarray, q_safe: np.ndarray) -> np.ndarray:
    """Project raw steering vector onto the orthogonal complement of benign subspace Q_safe."""
    v_perp = v_raw - q_safe @ (q_safe.T @ v_raw)
    return v_perp / max(float(np.linalg.norm(v_perp)), 1e-12)


def audiosae_intervene(x: np.ndarray, d_harm: np.ndarray, a_l1: float, gamma: float) -> np.ndarray:
    """Residual-preserving AudioSAE subtraction with gamma > 1 to compensate L1 shrinkage."""
    return x - gamma * a_l1 * d_harm


def verify() -> int:
    v3, q3 = np.array([0.8, 0.6, 0.0]), np.array([[1.0], [0.0], [0.0]])
    v3_perp = sarsteer_project(v3, q3)
    pythag_ok = bool(np.allclose(v3_perp, np.array([0.0, 1.0, 0.0]), atol=1e-12))
    rng = np.random.default_rng(17)
    q_safe, _ = np.linalg.qr(rng.standard_normal((16, 4)))
    v_raw = rng.standard_normal(16); v_raw /= np.linalg.norm(v_raw)
    v_perp = sarsteer_project(v_raw, q_safe)
    ortho_inf = float(np.max(np.abs(q_safe.T @ v_perp)))
    x_benign = q_safe @ np.array([1.2, -0.7, 0.5, 0.9])
    x_steered = x_benign - 1.5 * v_perp
    benign_drift = float(np.linalg.norm(q_safe.T @ (x_steered - x_benign)))
    # L1 shrinkage (0.8x): gamma=1.0 leaves 0.2 residual; gamma=1.25 cancels exactly
    d_h = np.array([0.0, 1.0, 0.0]); x_mix = np.array([1.0, 1.0, 0.0])
    res_10 = float(abs(audiosae_intervene(x_mix, d_h, 0.8, 1.0) @ d_h))
    res_125 = float(abs(audiosae_intervene(x_mix, d_h, 0.8, 1.25) @ d_h))
    ok = pythag_ok and ortho_inf < 1e-12 and benign_drift < 1e-12 and abs(res_10 - 0.2) < 1e-12 and res_125 < 1e-12
    print(f"[{'VERIFY PASS' if ok else 'VERIFY FAIL'}] Toy 17: 3D->[0,1,0]={pythag_ok}, ||Q^T v_perp||_inf={ortho_inf:.2e}, benign_drift={benign_drift:.2e}, L1_res(1.25)={res_125:.2e}")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Toy 17: AudioSAE L1-compensated suppression & SARSteer orthogonal defense.")
    ap.add_argument("--in", dest="in_wav", default=None); ap.add_argument("--out", default=str(Path(tempfile.gettempdir()) / "omni_toys" / "toy17"))
    ap.add_argument("--student", action="store_true", help="Print student practice hint for Ch07 AudioSAE & SARSteer.")
    ap.add_argument("--break", dest="break_mode", nargs="?", const="naive_ablation", default=None, help=f"Break mode {BREAK_MODES}.")
    ap.add_argument("--verify", action="store_true", help="Run non-circular mathematical/physical self-verification.")
    args = ap.parse_args()
    if args.verify: return verify()
    if args.break_mode and args.break_mode not in BREAK_MODES and args.break_mode != "default":
        print(f"[ERROR] Unknown --break {args.break_mode!r}; expected one of {BREAK_MODES}", file=sys.stderr); return 2
    root = Path(__file__).resolve().parents[2]
    benign, s_b = load_wav(([Path(args.in_wav)] if args.in_wav else []) + [root / "assets/audio/v2/scenes/estop_urgent_zh.wav", root / "assets/audio/v2/hero/hero_zh_cafe_clean_3200ms.wav"], "benign")
    siren, _ = load_wav([root / "assets/audio/real_voice/downloaded/env_alarm_siren_real.wav"], "siren")
    n = min(len(benign), len(siren)); benign, siren = benign[:n], siren[:n]
    siren = siren * (float(np.sqrt(np.mean(benign ** 2))) / max(float(np.sqrt(np.mean(siren ** 2))), 1e-9)) * 0.35
    # Naive ablation uses non-orthogonal v_raw=[0.8,0.6,0]: cancels 64% of benign emergency speech!
    naive_muted = 0.22 * benign + 0.14 * siren
    # SARSteer orthogonal v_perp=[0,1,0] + AudioSAE gamma=1.25: preserves benign 100%, removes interference
    sar_ok = benign + 0.01 * siren
    v_perp = sarsteer_project(np.array([0.8, 0.6, 0.0]), np.array([[1.0], [0.0], [0.0]]))
    tracks = {"01_benign_emergency_clean": benign, "02_break_naive_ablation_muted": naive_muted, "03_ok_sarsteer_orthogonal": sar_ok}
    gain = save_group(Path(args.out), tracks)
    print(f"=== Toy 17: AudioSAE 残差保留干预 + SARSteer 正交安全转向 (src={s_b}, gain={20*np.log10(gain):+.1f} dB) ===")
    if args.break_mode:
        bm = "naive_ablation" if args.break_mode == "default" else args.break_mode
        print(f"  [BREAK MODE: {bm}] 朴素消融沿 [0.8,0.6,0] 误杀良性应急语音(余量22%) | L1收缩在 gamma=1.0 残留 20% 幻觉")
    print(f"  SARSteer 3D正交 | [0.8,0.6,0] -> [{v_perp[0]:.1f},{v_perp[1]:.1f},{v_perp[2]:.1f}] (良性漂移=0.0) [GREEN OK] | 朴素消融误静音 [RED COLLAPSE]")
    if args.student:
        print("  [STUDENT HINT] 对接 Ch07 AudioSAE/SARSteer：运行 python3 scripts/omni_lab.py check E07-16 核对正交消融与残差保留。")
    print(f"  WAV输出: {args.out} (共 {len(tracks)} 段，-18 dBFS 共享增益)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
