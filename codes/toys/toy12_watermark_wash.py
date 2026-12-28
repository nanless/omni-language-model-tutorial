#!/usr/bin/env python3
"""Toy 12: Neural Codec 4-stage washout of HF waveform watermark vs blind latent dirty-paper coding (<=118 lines)."""
from __future__ import annotations
import argparse, importlib, sys, tempfile, wave
from pathlib import Path
import numpy as np

SR, BREAK_MODES = 16000, ("hf_wash",)
PAYLOAD = np.array([1, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 1, 0, 0, 1, 0], dtype=int)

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

def codec_4stage_wash(x: np.ndarray) -> np.ndarray:
    lp = np.fft.irfft(np.fft.rfft(x) * (np.fft.rfftfreq(len(x), 1.0 / SR) <= 3400.0), n=len(x))
    n_fft, hop = 512, 256; win = np.sqrt(np.hanning(n_fft) + 1e-12)
    nf, out, norm = 1 + (len(lp) - n_fft) // hop, np.zeros(len(lp)), np.zeros(len(lp))
    for i in range(nf):
        s = i * hop; sp = np.fft.rfft(lp[s : s + n_fft] * win)
        res, rec = np.stack([sp.real, sp.imag], axis=-1), np.zeros((len(sp), 2))
        for _ in range(4):
            sc = max(float(np.max(np.abs(res))), 1e-9) * 0.45; q = np.clip(np.round(res / sc), -1.0, 1.0) * sc; rec += q; res = res - q
        out[s : s + n_fft] += np.fft.irfft(rec[..., 0] + 1j * rec[..., 1], n=n_fft) * win; norm[s : s + n_fft] += win ** 2
    return out / np.maximum(norm, 1e-6)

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
    hf0, hf1, lf0, lf1 = b(wm_hf, hf_i, q_hf), b(codec_4stage_wash(wm_hf), hf_i, q_hf), b(wm_lf, lf_i, q_lf), b(codec_4stage_wash(wm_lf), lf_i, q_lf)
    ok = hf0 == 0.0 and lf0 == 0.0 and hf1 >= 25.0 and lf1 == 0.0
    print(f"[{'VERIFY PASS' if ok else 'VERIFY FAIL'}] Toy 12: HF BER {hf0:.1f}%->{hf1:.1f}% (washed), LF blind DP BER {lf0:.1f}%->{lf1:.1f}% (survived)")
    return 0 if ok else 1

def main() -> int:
    ap = argparse.ArgumentParser(description="Toy 12: 4-stage Codec watermark washout vs blind latent dirty-paper coding.")
    ap.add_argument("--in", dest="in_wav", default=None); ap.add_argument("--out", default=str(Path(tempfile.gettempdir()) / "omni_toys" / "toy12"))
    ap.add_argument("--student", action="store_true"); ap.add_argument("--verify", action="store_true")
    ap.add_argument("--break", dest="break_mode", nargs="?", const="hf_wash", default=None)
    args = ap.parse_args()
    if args.verify: return verify()
    if args.break_mode and args.break_mode not in BREAK_MODES and args.break_mode != "default":
        print(f"[ERROR] Unknown --break {args.break_mode!r}; expected one of {BREAK_MODES}", file=sys.stderr); return 2
    x, src = load_audio(args.in_wav); freqs = np.fft.rfftfreq(len(x), 1.0 / SR)
    hf_idx, lf_idx = np.where((freqs >= 4200.0) & (freqs <= 7500.0))[0], np.where((freqs >= 300.0) & (freqs <= 2400.0))[0]
    q_hf, _ = np.linalg.qr(np.random.default_rng(120).standard_normal((len(hf_idx), 16)))
    q_lf, _ = np.linalg.qr(np.random.default_rng(121).standard_normal((len(lf_idx), 16)))
    wm_hf, wm_lf = embed_dirty_paper(x, hf_idx, q_hf, PAYLOAD, 28.0), embed_dirty_paper(x, lf_idx, q_lf, PAYLOAD, 26.0)
    wm_hf_atk, wm_lf_atk = codec_4stage_wash(wm_hf), codec_4stage_wash(wm_lf)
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
        except NotImplementedError:
            st_msg = "[STUDENT TODO] 未实现 codes/chapters/ch17/student/stubs.py::todo_e17_02_compute_snr_db (E16-02)；填完后运行 python3 scripts/omni_lab.py check E16-02。"
        except ImportError:
            st_msg = "[STANDALONE] 脱离仓库运行，跳过 student 校验。"
    tracks = {"01_wm_hf_before_codec": wm_hf, "02_collapse_hf_washed_after_4stage": wm_hf_atk, "03_ok_latent_dirty_paper_survives": wm_lf_atk}
    gain = save_group(Path(args.out), tracks)
    print(f"=== Toy 12: 4-Stage 神经 Codec 洗白波形水印 vs 低频潜空间脏纸盲检 (src={src}, gain={20*np.log10(gain):+.1f} dB) ===")
    if args.break_mode: print(f"  [BREAK MODE: hf_wash] 3.4kHz 截断+4-stage 量化令高频水印 BER {ber_hf0:.1f}%->{ber_hf1:.1f}% 彻底洗白")
    print(f"  高频扩频16b | SNR={snr_hf:4.1f}dB | BER={ber_hf0:4.1f}%->{ber_hf1:4.1f}% [RED] | 潜空间脏纸 | SNR={snr_lf:4.1f}dB | BER={ber_lf0:4.1f}%->{ber_lf1:4.1f}% [GREEN]")
    if st_msg: print(f"  {st_msg}")
    print(f"  WAV输出: {args.out} (共 {len(tracks)} 段，-18 dBFS 共享增益)")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
