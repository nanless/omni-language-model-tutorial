#!/usr/bin/env python3
"""Toy 09: GRPO WER-only reward hacking (robotic chanting) vs prosody+KL guard (<=120 lines)."""
from __future__ import annotations
import argparse, importlib, sys, tempfile, wave
from pathlib import Path
import numpy as np

SR, BARS = 16000, "▁▂▃▄▅▆▇█"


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
    return 0.45 * np.sin(2 * np.pi * (210 + 40 * np.sin(2 * np.pi * 1.5 * t)) * t) * (0.3 + 0.7 * np.abs(np.sin(2 * np.pi * 2.1 * t))), "builtin_fallback"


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


def make_chanting(x: np.ndarray) -> np.ndarray:
    win = int(0.04 * SR)
    env = np.sqrt(np.convolve(x ** 2, np.ones(win) / win, mode="same") + 1e-4)
    flat = x / np.maximum(env, 0.03) * 0.14
    t = np.arange(len(x)) / SR
    cadence = 0.65 + 0.35 * np.sign(np.sin(2.0 * np.pi * 4.5 * t))
    return flat * cadence + 0.08 * np.sin(2 * np.pi * 185 * t) + 0.04 * np.sin(2 * np.pi * 370 * t)


def env_spark(x: np.ndarray, w: int = 32) -> tuple[str, float]:
    blk = len(x) // w
    rms = np.sqrt(np.mean(x[: blk * w].reshape(w, blk) ** 2, axis=1))
    return "".join(BARS[i] for i in np.clip((rms / max(rms.max(), 1e-9) * 7).astype(int), 0, 7)), float(rms.std() / max(rms.mean(), 1e-9))


def main() -> int:
    ap = argparse.ArgumentParser(description="Toy 09: GRPO WER-only chanting vs prosody+KL guard.")
    ap.add_argument("--in", dest="in_wav", default=None)
    ap.add_argument("--out", default=str(Path(tempfile.gettempdir()) / "omni_toys" / "toy09"))
    ap.add_argument("--student", action="store_true", help="Hook ch10 todo_e10_11_grpo_group_advantage.")
    args = ap.parse_args()
    r_wer = np.array([0.96, 0.95, 0.91, 0.92, 0.90, 0.89])
    r_pros = np.array([0.10, 0.12, 0.88, 0.92, 0.84, 0.80])
    kl_pen = np.array([0.35, 0.32, 0.04, 0.03, 0.05, 0.06])
    r_guarded = 0.55 * r_wer + 0.45 * r_pros - 0.50 * kl_pen
    adv = lambda r: (r - r.mean()) / max(float(r.std(ddof=0)), 1e-9)
    adv_bad, adv_ok = adv(r_wer), adv(r_guarded)
    st_msg = ""
    if args.student:
        root = Path(__file__).resolve().parents[2]
        if (root / "codes/chapters").is_dir() and str(root) not in sys.path:
            sys.path.insert(0, str(root))
        try:
            lp = np.full((6, 4), -1.0)
            res = importlib.import_module("codes.chapters.ch10.student.stubs").todo_e10_11_grpo_group_advantage(r_guarded, lp, lp, lp)
            ok = np.allclose(res["advantages"], adv_ok, atol=1e-3)
            st_msg = "[GREEN STUDENT PASS] E13-01 GRPO 组相对优势与 KL 护栏验收通过！" if ok else "[RED STUDENT CHECK] E13-01 优势计算不匹配，运行 omni_lab.py check E13-01。"
        except NotImplementedError:
            st_msg = "[STUDENT TODO] 未实现 codes/chapters/ch10/student/stubs.py::todo_e10_11_grpo_group_advantage (E13-01)；先听机械念经崩塌，填完后运行 python3 scripts/omni_lab.py check E13-01。"
        except ImportError:
            st_msg = "[STANDALONE] 脱离仓库运行，跳过 student 校验。"
    x, src = load_audio(args.in_wav)
    y_chant, y_guard = make_chanting(x), 0.92 * x + 0.08 * np.roll(x, 1)
    tracks = {"01_ref_natural": x, "02_collapse_wer_only_chanting": y_chant, "03_ok_prosody_kl_guard": y_guard}
    gain = save_group(Path(args.out), tracks)
    sp_nat, cv_nat = env_spark(x); sp_ch, cv_ch = env_spark(y_chant)
    print(f"=== Toy 09: GRPO 唯 WER 刷分机械念经 vs 韵律+KL 护栏 (src={src}, gain={20*np.log10(gain):+.1f} dB) ===")
    print(f"  自然语音包络 |{sp_nat}| 动态CV={cv_nat:.2f}")
    print(f"  唯WER念经机  |{sp_ch}| 动态CV={cv_ch:.2f} A_hat[念经]={adv_bad[0]:+.2f} [RED COLLAPSE] 奖励黑客压扁韵律")
    print(f"  韵律+KL护栏  |{sp_nat}| A_hat[念经]={adv_ok[0]:+.2f}, A_hat[自然]={adv_ok[3]:+.2f} [GREEN OK] 惩罚念经保韵律")
    if st_msg:
        print(f"  {st_msg}")
    print(f"  WAV输出: {args.out} (共 {len(tracks)} 段，-18 dBFS 共享增益)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
