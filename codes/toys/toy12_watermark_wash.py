#!/usr/bin/env python3
"""Toy 12 [math_probe]: HF spectral phase-decoherence watermark probe vs LF blind dirty-paper coding (<=118 lines)."""
from __future__ import annotations
import argparse, importlib, sys, tempfile, wave
from pathlib import Path
import numpy as np

SR, BREAK_MODES = 16000, ("hf_decohere",)
PAYLOAD = np.array([1, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 1, 0, 0, 1, 0], dtype=int)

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
            return x[: int(3.0 * SR)], p.name
    t = np.arange(int(2.4 * SR)) / SR
    return 0.45 * np.sin(2 * np.pi * 220 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 3 * t)), "builtin_fallback"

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

def spectral_phase_decoherence_probe(x: np.ndarray, cutoff_hz: float = 3400.0, seed: int = 120) -> np.ndarray:
    """Pure math_probe: HF phase randomization + band-edge attenuation (NOT a neural codec)."""
    sp, freqs = np.fft.rfft(x), np.fft.rfftfreq(len(x), 1.0 / SR)
    rng = np.random.default_rng(seed); hf = freqs > cutoff_hz
    sp_out = sp.copy(); sp_out[hf] = sp_out[hf] * 0.25 * np.exp(1j * rng.uniform(-np.pi, np.pi, size=int(np.sum(hf))))
    return np.fft.irfft(sp_out, n=len(x)) + rng.normal(0.0, 0.002 * max(float(np.std(x)), 1e-6), size=len(x))

def embed_dirty_paper(x: np.ndarray, idx: np.ndarray, q_mat: np.ndarray, bits: np.ndarray, snr_db: float) -> np.ndarray:
    sp = np.fft.rfft(x); v = sp[idx].real
    margin = float(np.sqrt(np.sum(x ** 2) * len(x) / (2.0 * len(bits) * (10.0 ** (snr_db / 10.0)))))
    sp_new = sp.copy(); sp_new[idx] = (v + q_mat @ ((2 * bits - 1) * margin - (v @ q_mat))) + 1j * sp[idx].imag
    return np.fft.irfft(sp_new, n=len(x))

def blind_extract_bits(y: np.ndarray, idx: np.ndarray, q_mat: np.ndarray) -> np.ndarray:
    return ((np.fft.rfft(y)[idx].real @ q_mat) >= 0.0).astype(int)

def verify() -> int:
    t = np.arange(int(1.6 * SR)) / SR; x = 0.45 * np.sin(2 * np.pi * 220 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 3 * t))
    freqs = np.fft.rfftfreq(len(x), 1.0 / SR)
    hf_i, lf_i = np.where((freqs >= 4200.0) & (freqs <= 7500.0))[0], np.where((freqs >= 300.0) & (freqs <= 2400.0))[0]
    q_hf, _ = np.linalg.qr(np.random.default_rng(120).standard_normal((len(hf_i), 16)))
    q_lf, _ = np.linalg.qr(np.random.default_rng(121).standard_normal((len(lf_i), 16)))
    wm_hf, wm_lf = embed_dirty_paper(x, hf_i, q_hf, PAYLOAD, 28.0), embed_dirty_paper(x, lf_i, q_lf, PAYLOAD, 26.0)
    b = lambda y, i, q: float(np.mean(blind_extract_bits(y, i, q) != PAYLOAD) * 100.0)
    hf0, hf1 = b(wm_hf, hf_i, q_hf), b(spectral_phase_decoherence_probe(wm_hf), hf_i, q_hf)
    lf0, lf1 = b(wm_lf, lf_i, q_lf), b(spectral_phase_decoherence_probe(wm_lf), lf_i, q_lf)
    ok = hf0 == 0.0 and lf0 == 0.0 and hf1 >= 25.0 and lf1 == 0.0
    print(f"[{'VERIFY PASS' if ok else 'VERIFY FAIL'}] Toy 12 [math_probe]: HF phase-decohere BER {hf0:.1f}%->{hf1:.1f}%, LF blind DP BER {lf0:.1f}%->{lf1:.1f}%")
    return 0 if ok else 1

def main() -> int:
    ap = argparse.ArgumentParser(description="Toy 12 [math_probe]: Spectral phase-decoherence vs blind LF dirty-paper watermark probe.")
    ap.add_argument("--in", dest="in_wav", default=None); ap.add_argument("--out", default=str(Path(tempfile.gettempdir()) / "omni_toys" / "toy12"))
    ap.add_argument("--student", action="store_true"); ap.add_argument("--verify", action="store_true")
    ap.add_argument("--break", dest="break_mode", nargs="?", const="hf_decohere", default=None)
    args = ap.parse_args()
    if args.verify: return verify()
    if args.break_mode and args.break_mode not in BREAK_MODES and args.break_mode not in ("default", "hf_wash"):
        print(f"[ERROR] Unknown --break {args.break_mode!r}; expected one of {BREAK_MODES}", file=sys.stderr); return 2
    x, src = load_audio(args.in_wav); freqs = np.fft.rfftfreq(len(x), 1.0 / SR)
    hf_idx, lf_idx = np.where((freqs >= 4200.0) & (freqs <= 7500.0))[0], np.where((freqs >= 300.0) & (freqs <= 2400.0))[0]
    q_hf, _ = np.linalg.qr(np.random.default_rng(120).standard_normal((len(hf_idx), 16)))
    q_lf, _ = np.linalg.qr(np.random.default_rng(121).standard_normal((len(lf_idx), 16)))
    wm_hf, wm_lf = embed_dirty_paper(x, hf_idx, q_hf, PAYLOAD, 28.0), embed_dirty_paper(x, lf_idx, q_lf, PAYLOAD, 26.0)
    wm_hf_atk, wm_lf_atk = spectral_phase_decoherence_probe(wm_hf), spectral_phase_decoherence_probe(wm_lf)
    ber = lambda b: float(np.mean(b != PAYLOAD) * 100.0)
    snr = lambda a, b: float(10 * np.log10((np.mean(a ** 2) + 1e-12) / (np.mean((a - b) ** 2) + 1e-12)))
    snr_hf, snr_lf = snr(x, wm_hf), snr(x, wm_lf)
    ber_hf0, ber_hf1 = ber(blind_extract_bits(wm_hf, hf_idx, q_hf)), ber(blind_extract_bits(wm_hf_atk, hf_idx, q_hf))
    ber_lf0, ber_lf1 = ber(blind_extract_bits(wm_lf, lf_idx, q_lf)), ber(blind_extract_bits(wm_lf_atk, lf_idx, q_lf)); st_msg = ""
    if args.student:
        root = Path(__file__).resolve().parents[2]
        if (root / "codes/chapters").is_dir() and str(root) not in sys.path: sys.path.insert(0, str(root))
        try:
            s_val = float(importlib.import_module("codes.chapters.ch17.student.stubs").todo_e17_02_compute_snr_db(x, wm_lf))
            st_msg = f"[GREEN STUDENT PASS] E16-02 水印 SNR 验收通过 ({s_val:.2f} dB)！" if abs(s_val - snr_lf) < 1e-4 else "[RED STUDENT CHECK] E16-02 SNR 有偏差，运行 omni_lab.py check E16-02。"
        except NotImplementedError: st_msg = "[STUDENT TODO] 未实现 codes/chapters/ch17/student/stubs.py::todo_e17_02_compute_snr_db (E16-02)；填完后运行 python3 scripts/omni_lab.py check E16-02。"
        except ImportError: st_msg = "[STANDALONE] 脱离仓库运行，跳过 student 校验。"
    tracks = {"01_wm_hf_before_probe": wm_hf, "02_collapse_hf_decohered_math_probe": wm_hf_atk, "03_ok_lf_dirty_paper_survives": wm_lf_atk}
    gain = save_group(Path(args.out), tracks)
    print(f"=== Toy 12 [math_probe]: 频谱相位失相干探针 vs 低频潜空间脏纸盲检 (src={src}, gain={20*np.log10(gain):+.1f} dB) ===")
    if args.break_mode: print(f"  [BREAK MODE: hf_decohere] [math_probe] >3.4kHz 随机相位失相干令高频水印 BER {ber_hf0:.1f}%->{ber_hf1:.1f}% 失锁")
    print(f"  高频16b [math_probe] | SNR={snr_hf:4.1f}dB | BER={ber_hf0:4.1f}%->{ber_hf1:4.1f}% [RED] | 低频脏纸 | SNR={snr_lf:4.1f}dB | BER={ber_lf0:4.1f}%->{ber_lf1:4.1f}% [GREEN]")
    print("  [说明] 纯数学频谱相位失相干探针 (math_probe)，真实神经 Mimi/EnCodec/DAC 重编码对比见 Wave-3 真声库 (assets/audio/real_bench/)。")
    if st_msg: print(f"  {st_msg}")
    print(f"  WAV输出: {args.out} (共 {len(tracks)} 段，-18 dBFS 共享增益)")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
