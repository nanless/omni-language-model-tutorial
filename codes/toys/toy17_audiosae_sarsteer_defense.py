#!/usr/bin/env python3
"""Toy 17: STFT-subspace SARSteer (I-Q_safe Q_safe^T) & BatchTopK AudioSAE zeroing (<=118 lines)."""
from __future__ import annotations
import argparse, sys, tempfile, wave
from pathlib import Path
import numpy as np

SR, BREAK_MODES = 16000, ("naive_ablation", "oversub_1p20")

def load_wav(cands: list[Path], kind: str) -> tuple[np.ndarray, str]:
    for p in cands:
        if p.is_file():
            with wave.open(str(p), "rb") as wf:
                sr_in, ch = wf.getframerate(), wf.getnchannels()
                x = np.frombuffer(wf.readframes(wf.getnframes()), np.int16).astype(np.float64) / 32768.0
            x = x.reshape(-1, ch).mean(axis=1) if ch > 1 else x
            if sr_in != SR: x = np.interp(np.linspace(0, 1, int(round(len(x) * SR / sr_in)), endpoint=False), np.linspace(0, 1, len(x), endpoint=False), x)
            return x[: int(2.6 * SR)], p.name
    t = np.arange(int(2.2 * SR)) / SR
    if kind == "siren": return 0.25 * np.sin(2 * np.pi * (950 + 250 * np.sin(2 * np.pi * 2.5 * t)) * t), "builtin_siren"
    return 0.42 * np.sin(2 * np.pi * 260 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 3.5 * t)) + 0.18 * np.sin(2 * np.pi * 780 * t), "builtin_speech"

def save_group(out_dir: Path, tracks: dict[str, np.ndarray]) -> float:
    out_dir.mkdir(parents=True, exist_ok=True); fade, faded = int(0.015 * SR), {}
    for k, v in tracks.items():
        y, n = np.array(v, dtype=np.float64, copy=True), min(fade, len(v) // 2)
        if n > 0: r = np.sin(np.linspace(0.0, np.pi / 2.0, n)) ** 2; y[:n] *= r; y[-n:] *= r[::-1]
        faded[k] = y
    g = min((10.0 ** (-18.0 / 20.0)) / max(float(np.sqrt(np.mean(faded["01_benign_speech_clean"] ** 2))), 1e-9), 0.94 / max(max(float(np.max(np.abs(v))) for v in faded.values()), 1e-9))
    for name, y in faded.items():
        pcm = np.clip(np.round(y * g * 32767.0), -32767, 32767).astype(np.int16)
        with wave.open(str(out_dir / f"{name}.wav"), "wb") as wf: wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(SR); wf.writeframes(pcm.tobytes())
    return g

def stft_real(x: np.ndarray, n_fft: int = 256, hop: int = 128) -> np.ndarray:
    win = np.sqrt(np.hanning(n_fft) + 1e-12); nf = 1 + (len(x) - n_fft) // hop
    sp = np.fft.rfft(np.stack([x[i * hop : i * hop + n_fft] * win for i in range(nf)]), axis=1)
    return np.concatenate([sp.real, sp.imag], axis=1)

def istft_real(h: np.ndarray, n_len: int, n_fft: int = 256, hop: int = 128) -> np.ndarray:
    win = np.sqrt(np.hanning(n_fft) + 1e-12); nb = h.shape[1] // 2
    sp = h[:, :nb] + 1j * h[:, nb:]; out, norm = np.zeros(n_len), np.zeros(n_len)
    for i, fr in enumerate(np.fft.irfft(sp, n=n_fft, axis=1)):
        s = i * hop; out[s : s + n_fft] += fr * win; norm[s : s + n_fft] += win ** 2
    return out / np.maximum(norm, 1e-6)

def sarsteer_project(v_raw: np.ndarray, q_safe: np.ndarray) -> np.ndarray:
    v_perp = v_raw - q_safe @ (q_safe.T @ v_raw)
    return v_perp / max(float(np.linalg.norm(v_perp)), 1e-12)

def batch_topk_sparse(z: np.ndarray, k: int) -> np.ndarray:
    flat = z.reshape(-1); n_keep = max(1, min(int(z.shape[0] * k), flat.size))
    out = np.zeros_like(flat); idx = np.argpartition(np.abs(flat), -n_keep)[-n_keep:]; out[idx] = flat[idx]
    return out.reshape(z.shape)

def verify() -> int:
    v3_perp = sarsteer_project(np.array([0.8, 0.6, 0.0]), np.array([[1.0], [0.0], [0.0]]))
    pythag_ok = bool(np.allclose(v3_perp, np.array([0.0, 1.0, 0.0]), atol=1e-12))
    rng = np.random.default_rng(17); q_safe, _ = np.linalg.qr(rng.standard_normal((16, 4)))
    v_raw = rng.standard_normal(16); v_raw /= np.linalg.norm(v_raw)
    v_perp = sarsteer_project(v_raw, q_safe); ortho_inf = float(np.max(np.abs(q_safe.T @ v_perp)))
    # Eq.13 additive steering: h' = h + eta * v_perp preserves benign subspace Q_safe strictly
    x_benign = q_safe @ np.array([1.2, -0.7, 0.5, 0.9]); h_steered = x_benign + 1.5 * v_perp
    benign_drift = float(np.linalg.norm(q_safe.T @ (h_steered - x_benign)))
    # Zero-shrinkage BatchTopK SAE: gamma=1.0 zeros exactly; gamma=1.20 overshoots to -0.50 (sign flip)
    d_h = np.array([0.0, 1.0, 0.0]); x_mix = np.array([1.0, 2.5, 0.0]); f_btk = float(x_mix @ d_h)
    p_10, p_12 = float((x_mix - 1.0 * f_btk * d_h) @ d_h), float((x_mix - 1.20 * f_btk * d_h) @ d_h)
    ok = pythag_ok and ortho_inf < 1e-12 and benign_drift < 1e-12 and abs(p_10) < 1e-12 and p_12 < -0.49
    print(f"[{'VERIFY PASS' if ok else 'VERIFY FAIL'}] Toy 17: Eq13(h+eta*v_perp) drift={benign_drift:.2e}, ||Q^T v_perp||_inf={ortho_inf:.2e}, BatchTopK(g=1.0:{p_10:+.2f}, g=1.20:{p_12:+.2f})")
    return 0 if ok else 1

def main() -> int:
    ap = argparse.ArgumentParser(description="Toy 17: STFT-subspace SARSteer orthogonal projection & BatchTopK AudioSAE.")
    ap.add_argument("--in", dest="in_wav", default=None); ap.add_argument("--out", default=str(Path(tempfile.gettempdir()) / "omni_toys" / "toy17"))
    ap.add_argument("--student", action="store_true"); ap.add_argument("--verify", action="store_true")
    ap.add_argument("--break", dest="break_mode", nargs="?", const="naive_ablation", default=None)
    args = ap.parse_args()
    if args.verify: return verify()
    if args.break_mode and args.break_mode not in BREAK_MODES and args.break_mode not in ("default", "l1_shrink"):
        print(f"[ERROR] Unknown --break {args.break_mode!r}; expected one of {BREAK_MODES}", file=sys.stderr); return 2
    root = Path(__file__).resolve().parents[2]
    benign, s_b = load_wav(([Path(args.in_wav)] if args.in_wav else []) + [root / "assets/audio/real_voice/downloaded/zh_female_clean.wav", root / "assets/audio/real_voice/downloaded/en_female_clean.wav", root / "assets/audio/real_voice/rv_001_50.wav"], "benign")
    siren, _ = load_wav([root / "assets/audio/real_voice/downloaded/env_alarm_siren_real.wav"], "siren")
    n = min(len(benign), len(siren)); benign, siren = benign[:n], siren[:n]
    siren = siren * (float(np.sqrt(np.mean(benign ** 2))) / max(float(np.sqrt(np.mean(siren ** 2))), 1e-9)) * 0.35
    h_b, h_s = stft_real(benign), stft_real(siren); h_m = h_b + h_s
    _, _, vt_b = np.linalg.svd(h_b, full_matrices=False); q_safe = vt_b[:16, :].T
    _, _, vt_s = np.linalg.svd(h_s, full_matrices=False); v_raw = vt_s[:12, :].T
    v_perp, _ = np.linalg.qr(v_raw - q_safe @ (q_safe.T @ v_raw))
    v_naive, _ = np.linalg.qr(np.hstack([v_raw, q_safe[:, :6]]))
    f_btk = batch_topk_sparse(h_m @ v_perp, k=8)
    h_ok = h_m - 1.0 * (f_btk @ v_perp.T); h_over = h_m - 1.20 * (f_btk @ v_perp.T)
    h_naive = h_m - (h_m @ v_naive) @ v_naive.T
    bm = "oversub_1p20" if args.break_mode in ("oversub_1p20", "l1_shrink") else "naive_ablation"
    y_brk = istft_real(h_over if bm == "oversub_1p20" else h_naive, n); y_ok = istft_real(h_ok, n)
    drift_ok = float(np.max(np.abs((h_ok - h_m) @ q_safe))); drift_naive = float(np.linalg.norm((h_naive - h_m) @ q_safe) / max(np.linalg.norm(h_b @ q_safe), 1e-9))
    over_ratio = float(np.sum((h_over @ v_perp) * f_btk) / max(np.sum(f_btk ** 2), 1e-12))
    tracks = {"01_benign_speech_clean": benign, "02_break_nonortho_or_oversub": y_brk, "03_ok_sarsteer_batchtopk": y_ok}
    gain = save_group(Path(args.out), tracks)
    print(f"=== Toy 17: STFT子空间 SARSteer (I-Q_safe Q_safe^T) + BatchTopK AudioSAE (src={s_b}, gain={20*np.log10(gain):+.1f} dB) ===")
    if args.break_mode: print(f"  [BREAK MODE: {bm}] 非正交消融良性主子空间损失={drift_naive*100:.1f}% | gamma=1.20 过减符号比={over_ratio:+.2f} (反相溢出)")
    print(f"  SARSteer正交+BatchTopK(gamma=1.0) | 良性子空间漂移={drift_ok:.2e} [GREEN OK] | 非正交误伤={drift_naive*100:.1f}% | gamma=1.20反相比={over_ratio:+.2f} [RED]")
    if args.student: print("  [STUDENT HINT] 对接 Ch16/Ch27 AudioSAE/SARSteer：运行 python3 scripts/omni_lab.py check E07-16 核对正交消融与残差保留。")
    print(f"  WAV输出: {args.out} (共 {len(tracks)} 段，-18 dBFS 共享增益)")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
