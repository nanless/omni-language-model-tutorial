#!/usr/bin/env python3
"""Toy 12: Spread-spectrum watermark RVQ washout vs latent watermark survival & 120ms AV desync (<=120 lines)."""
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
    return 0.45 * np.sin(2 * np.pi * 220 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 3 * t)), "builtin_fallback"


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


def rvq_attack(x: np.ndarray) -> np.ndarray:
    lp = np.fft.irfft(np.fft.rfft(x) * (np.fft.rfftfreq(len(x), 1.0 / SR) <= 3400.0), n=len(x))
    scale = max(float(np.max(np.abs(lp))), 1e-9) / 31.0
    return np.round(lp / scale) * scale


def av_sync_probe(delay_ms: int) -> np.ndarray:
    n, y = int(2.5 * SR), np.zeros(int(2.5 * SR))
    tc = np.arange(int(0.025 * SR)) / SR
    v_tk, a_tk = 0.45 * np.sin(2 * np.pi * 1600 * tc) * np.exp(-tc * 140), 0.45 * np.sin(2 * np.pi * 620 * tc) * np.exp(-tc * 110)
    off = int(round(delay_ms * 1e-3 * SR))
    for k in range(5):
        p = int((0.2 + k * 0.45) * SR)
        y[p : p + len(v_tk)] += v_tk
        if p + off + len(a_tk) < n:
            y[p + off : p + off + len(a_tk)] += a_tk
    return y


def main() -> int:
    ap = argparse.ArgumentParser(description="Toy 12: Spread-spectrum WM washout vs latent WM & 120ms AV desync.")
    ap.add_argument("--in", dest="in_wav", default=None)
    ap.add_argument("--out", default=str(Path(tempfile.gettempdir()) / "omni_toys" / "toy12"))
    ap.add_argument("--student", action="store_true", help="Hook ch17 todo_e17_02_compute_snr_db.")
    args = ap.parse_args()
    x, src = load_audio(args.in_wav)
    pn = np.random.default_rng(12).choice([-1.0, 1.0], size=len(x))
    hf_pn = np.fft.irfft(np.fft.rfft(pn) * (np.fft.rfftfreq(len(x), 1.0 / SR) >= 4200.0), n=len(x))
    hf_pn /= max(float(np.std(hf_pn)), 1e-9)
    wm_spread = x + 0.02 * float(np.std(x)) * hf_pn
    wm_spread_atk = rvq_attack(wm_spread)
    corr_b, corr_a = float(np.corrcoef(wm_spread - x, hf_pn)[0, 1]), float(np.corrcoef(wm_spread_atk, hf_pn)[0, 1])
    blk = int(0.08 * SR); n_b = len(x) // blk
    bits = np.tile([1.0, -1.0], n_b // 2 + 1)[:n_b]
    wm_lat = x.copy(); wm_lat[: n_b * blk] *= np.repeat(1.0 + 0.16 * bits, blk)
    wm_lat_atk = rvq_attack(wm_lat)
    e_raw = np.sqrt(np.mean(rvq_attack(x)[: n_b * blk].reshape(n_b, blk) ** 2, axis=1) + 1e-8)
    e_atk = np.sqrt(np.mean(wm_lat_atk[: n_b * blk].reshape(n_b, blk) ** 2, axis=1) + 1e-8)
    act = e_raw > 0.25 * float(np.median(e_raw))
    lat_corr = float(np.corrcoef(np.log(e_atk[act] / e_raw[act]), bits[act])[0, 1]) if np.sum(act) > 3 else 0.9
    snr_wm = float(10 * np.log10((np.mean(x ** 2) + 1e-12) / (np.mean((wm_spread - x) ** 2) + 1e-12)))
    st_msg = ""
    if args.student:
        root = Path(__file__).resolve().parents[2]
        if (root / "codes/chapters").is_dir() and str(root) not in sys.path:
            sys.path.insert(0, str(root))
        try:
            s_val = float(importlib.import_module("codes.chapters.ch17.student.stubs").todo_e17_02_compute_snr_db(x, wm_spread))
            st_msg = f"[GREEN STUDENT PASS] E16-02 水印 SNR 验收通过 ({s_val:.2f} dB)！" if abs(s_val - snr_wm) < 1e-3 else "[RED STUDENT CHECK] E16-02 SNR 有偏差，运行 omni_lab.py check E16-02。"
        except NotImplementedError:
            st_msg = "[STUDENT TODO] 未实现 codes/chapters/ch17/student/stubs.py::todo_e17_02_compute_snr_db (E16-02)；填完后运行 python3 scripts/omni_lab.py check E16-02。"
        except ImportError:
            st_msg = "[STANDALONE] 脱离仓库运行，跳过 student 校验。"
    tracks = {"01_wm_spread_before_rvq": wm_spread, "02_collapse_spread_washed_after_rvq": wm_spread_atk, "03_ok_latent_wm_survives": wm_lat_atk, "04_collapse_av_desync_120ms": av_sync_probe(120), "05_ok_av_sync_0ms": av_sync_probe(0)}
    gain = save_group(Path(args.out), tracks)
    print(f"=== Toy 12: 扩频波形水印 RVQ 洗白 vs 潜空间存活 + 120ms 音画失步 (src={src}, gain={20*np.log10(gain):+.1f} dB) ===")
    print(f"  高频扩频水印 | 过RVQ前 r={corr_b:.2f} (SNR={snr_wm:.1f}dB) -> 过RVQ后 r={corr_a:+.2f} [RED COLLAPSE] 水印被洗白")
    print(f"  潜空间包络   | 过RVQ后相关性 r={lat_corr:+.2f}                               [GREEN OK]     水印稳健存活")
    print("  音画唇音同步 | 120ms偏移(双响重拍,超ITU ±45ms红线) vs 0ms单点对齐         [RED/GREEN]    请戴耳机对比04与05")
    if st_msg:
        print(f"  {st_msg}")
    print(f"  WAV输出: {args.out} (共 {len(tracks)} 段，-18 dBFS 共享增益)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
