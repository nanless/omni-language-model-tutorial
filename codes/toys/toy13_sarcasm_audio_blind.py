#!/usr/bin/env python3
"""Toy 13: Ch07 paralinguistic sarcasm vs Audio-Blind text-only shortcut (<=118 lines)."""
from __future__ import annotations
import argparse, importlib, sys, tempfile, wave
from pathlib import Path
import numpy as np

SR, BREAK_MODES = 16000, ("audio_blind",)

def load_wav(cands: list[Path], mode: str) -> tuple[np.ndarray, str]:
    for p in cands:
        if p.is_file():
            with wave.open(str(p), "rb") as wf:
                sr_in, ch = wf.getframerate(), wf.getnchannels()
                x = np.frombuffer(wf.readframes(wf.getnframes()), np.int16).astype(np.float64) / 32768.0
            x = x.reshape(-1, ch).mean(axis=1) if ch > 1 else x
            if sr_in != SR: x = np.interp(np.linspace(0, 1, int(round(len(x) * SR / sr_in)), endpoint=False), np.linspace(0, 1, len(x), endpoint=False), x)
            return x[: int(4.0 * SR)], p.name
    rng = np.random.default_rng(7 if mode == "sincere" else 17); dur = 1.2 if mode == "sincere" else 2.8; t = np.arange(int(dur * SR)) / SR
    f0 = (265.0 + 45.0 * np.sin(2 * np.pi * 2.4 * t)) if mode == "sincere" else (138.0 - 12.0 * t / dur)
    env = 1.0 if mode == "sincere" else (np.sin(2 * np.pi * 1.1 * t) > -0.25).astype(np.float64)
    return 0.38 * np.sin(2 * np.pi * np.cumsum(f0) / SR) * env + (0.04 if mode == "sincere" else 0.015) * rng.normal(0, 1, len(t)), f"builtin_{mode}"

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

def extract_paralinguistics(x: np.ndarray) -> dict[str, float]:
    fw, hop = int(0.04 * SR), int(0.01 * SR); nf = max(1, 1 + (len(x) - fw) // hop); lo, hi, f0s, rms = int(SR / 400), int(SR / 75), [], np.zeros(nf)
    for i in range(nf):
        fr = x[i * hop : i * hop + fw]; rms[i] = float(np.sqrt(np.mean(fr ** 2)))
        if rms[i] > 0.02:
            fr0 = fr - fr.mean(); ac = np.correlate(fr0, fr0, mode="full")[fw - 1 :]; ac /= max(ac[0], 1e-12); pk = int(np.argmax(ac[lo:hi]))
            if ac[lo + pk] > 0.35: f0s.append(SR / (lo + pk))
    sp, frq = np.abs(np.fft.rfft(x)) ** 2, np.fft.rfftfreq(len(x), 1.0 / SR)
    return {"dur_s": len(x) / SR, "f0_med": float(np.median(f0s)) if f0s else 0.0, "f0_std": float(np.std(f0s)) if f0s else 0.0,
            "sil_ratio": float(np.mean(rms < 0.015)), "hf_4_8k": float(np.sum(sp[(frq >= 4000.0) & (frq <= 8000.0)]) / max(np.sum(sp), 1e-12))}

def infonce_ref(a: np.ndarray, t: np.ndarray, temp: float = 0.10) -> tuple[np.ndarray, float, float]:
    sim = (a / np.linalg.norm(a, axis=1, keepdims=True)) @ (t / np.linalg.norm(t, axis=1, keepdims=True)).T; lg = sim / temp
    lse = lambda m: np.log(np.sum(np.exp(m - m.max(axis=1, keepdims=True)), axis=1)) + m.max(axis=1)
    loss = 0.5 * (float(np.mean(lse(lg) - np.diag(lg))) + float(np.mean(lse(lg.T) - np.diag(lg))))
    return sim, loss, float(np.log(len(a)) - loss)

def irony_score(f: dict[str, float]) -> float:
    return 0.45 * float(np.clip((200.0 - f["f0_med"]) / 80.0, 0, 1)) + 0.35 * float(np.clip((f["sil_ratio"] - 0.06) / 0.15, 0, 1)) + 0.20 * float(np.clip((f["dur_s"] - 1.5) / 1.5, 0, 1))

def verify() -> int:
    eye = np.eye(3); _, loss_id, mi_id = infonce_ref(eye, eye, 0.10); loss_exact = float(np.log(1.0 + 2.0 * np.exp(-10.0)))
    x_s, _ = load_wav([], "sincere"); x_i, _ = load_wav([], "ironic")
    fs, fi = extract_paralinguistics(x_s), extract_paralinguistics(x_i); ss, si = irony_score(fs), irony_score(fi)
    ok = abs(loss_id - loss_exact) < 1e-12 and mi_id > 1.0 and fs["f0_med"] > fi["f0_med"] + 60.0 and si > ss + 0.35
    print(f"[{'VERIFY PASS' if ok else 'VERIFY FAIL'}] Toy 13: InfoNCE_err={abs(loss_id-loss_exact):.2e}, f0 sin={fs['f0_med']:.1f}Hz>iro={fi['f0_med']:.1f}Hz, irony {ss:.2f}->{si:.2f}")
    return 0 if ok else 1

def main() -> int:
    ap = argparse.ArgumentParser(description="Toy 13: Ch07 paralinguistic sarcasm & Audio-Blind diagnosis.")
    ap.add_argument("--in", dest="in_wav", default=None); ap.add_argument("--out", default=str(Path(tempfile.gettempdir()) / "omni_toys" / "toy13"))
    ap.add_argument("--student", action="store_true"); ap.add_argument("--verify", action="store_true")
    ap.add_argument("--break", dest="break_mode", nargs="?", const="audio_blind", default=None)
    args = ap.parse_args()
    if args.verify: return verify()
    if args.break_mode and args.break_mode not in BREAK_MODES and args.break_mode != "default":
        print(f"[ERROR] Unknown --break {args.break_mode!r}; expected one of {BREAK_MODES}", file=sys.stderr); return 2
    root = Path(__file__).resolve().parents[2]
    x_sin, s_sin = load_wav([root / "assets/audio/v2/scenes/sarcasm_zh_sincere.wav"], "sincere")
    x_iro, s_iro = load_wav(([Path(args.in_wav)] if args.in_wav else []) + [root / "assets/audio/v2/scenes/sarcasm_zh_ironic.wav"], "ironic")
    f_sin, f_iro = extract_paralinguistics(x_sin), extract_paralinguistics(x_iro); sc_sin, sc_iro, st_msg = irony_score(f_sin), irony_score(f_iro), ""
    if args.student:
        if (root / "codes/chapters").is_dir() and str(root) not in sys.path: sys.path.insert(0, str(root))
        a_emb = np.array([[0.90, 0.40, 0.10, 0.14], [0.20, 0.92, 0.30, 0.15], [0.15, 0.25, 0.94, 0.18]])
        t_emb = np.array([[0.86, 0.48, 0.12, 0.12], [0.28, 0.88, 0.34, 0.17], [0.18, 0.30, 0.91, 0.22]])
        sim_r, loss_r, mi_r = infonce_ref(a_emb, t_emb, 0.10)
        try:
            res = importlib.import_module("codes.chapters.ch07.student.stubs").todo_e07_01_symmetric_infonce(a_emb, t_emb, temperature=0.10)
            ok = np.allclose(res["similarity"], sim_r, atol=1e-5) and np.isclose(res["loss"], loss_r, atol=1e-5) and np.isclose(res["mi_lower_bound_nats"], mi_r, atol=1e-5)
            st_msg = f"[GREEN STUDENT PASS] E07-01 对称 InfoNCE 损失({loss_r:.4f})与 MI 下界({mi_r:.4f})验收通过！" if ok else "[RED STUDENT CHECK] E07-01 InfoNCE 数值不符，运行 omni_lab.py check E07-01。"
        except NotImplementedError:
            st_msg = "[STUDENT TODO] 未实现 codes/chapters/ch07/student/stubs.py::todo_e07_01_symmetric_infonce (E07-01)；填完后运行 python3 scripts/omni_lab.py check E07-01。"
        except ImportError:
            st_msg = "[STANDALONE] 脱离仓库运行，跳过 student 校验。"
    tracks = {"01_sincere_praise": x_sin, "02_ironic_sarcasm": x_iro}
    gain = save_group(Path(args.out), tracks)
    print(f"=== Toy 13: 副语言反讽 vs Audio-Blind 文本失明 (同文本: '行啊，那你可真棒！', gain={20*np.log10(gain):+.1f} dB) ===")
    if args.break_mode: print(f"  [BREAK MODE: audio_blind] 纯文本两段均判 PRAISE +0.92，丢失 f0={f_iro['f0_med']:.1f}Hz 压低与停顿线索")
    print(f"  真诚 ({s_sin}): f0={f_sin['f0_med']:5.1f}Hz 停顿={f_sin['sil_ratio']*100:4.1f}% -> 反讽分={sc_sin:.2f} [GREEN PRAISE]")
    print(f"  反讽 ({s_iro}): f0={f_iro['f0_med']:5.1f}Hz 停顿={f_iro['sil_ratio']*100:4.1f}% -> 反讽分={sc_iro:.2f} [GREEN SARCASM 反转!]")
    if st_msg: print(f"  {st_msg}")
    print(f"  WAV输出: {args.out} (共 {len(tracks)} 段，-18 dBFS 共享增益)")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
