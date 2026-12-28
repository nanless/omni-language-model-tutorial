#!/usr/bin/env python3
"""Toy 09: GRPO WER-only reward hacking vs prosody+KL guard on real contrast WAVs (<=118 lines)."""
from __future__ import annotations
import argparse, importlib, sys, tempfile, wave
from pathlib import Path
import numpy as np

SR, BARS, BREAK_MODES = 16000, "▁▂▃▄▅▆▇█", ("wer_only",)

def load_wav(cands: list[Path], mode: str) -> tuple[np.ndarray, str]:
    for p in cands:
        if p.is_file():
            with wave.open(str(p), "rb") as wf:
                sr_in, ch = wf.getframerate(), wf.getnchannels()
                x = np.frombuffer(wf.readframes(wf.getnframes()), np.int16).astype(np.float64) / 32768.0
            x = x.reshape(-1, ch).mean(axis=1) if ch > 1 else x
            if sr_in != SR: x = np.interp(np.linspace(0, 1, int(round(len(x) * SR / sr_in)), endpoint=False), np.linspace(0, 1, len(x), endpoint=False), x)
            return x[: int(3.2 * SR)], p.name
    t = np.arange(int(2.4 * SR)) / SR
    f0 = 175.0 if mode == "robot" else (210.0 + 48.0 * np.sin(2 * np.pi * 1.4 * t))
    env = 0.55 + 0.08 * np.sin(2 * np.pi * 3.0 * t) if mode == "robot" else 0.25 + 0.75 * np.abs(np.sin(2 * np.pi * 2.1 * t))
    return 0.40 * np.sin(2 * np.pi * np.cumsum(f0) / SR) * env, f"builtin_{mode}"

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

def prosody_features(x: np.ndarray) -> tuple[str, float, float, float]:
    fw, hop = int(0.04 * SR), int(0.01 * SR); nf = max(1, 1 + (len(x) - fw) // hop)
    frms = np.array([np.sqrt(np.mean(x[i * hop : i * hop + fw] ** 2)) for i in range(nf)])
    act = frms > 0.03; cv_act = float(frms[act].std() / max(frms[act].mean(), 1e-9)) if np.any(act) else 0.0
    lo, hi, f0s = int(SR / 400), int(SR / 80), []
    for i in range(nf):
        if frms[i] > 0.03:
            fr = x[i * hop : i * hop + fw]; fr = fr - fr.mean()
            ac = np.correlate(fr, fr, mode="full")[fw - 1 :]; ac /= max(ac[0], 1e-12); pk = int(np.argmax(ac[lo:hi]))
            if ac[lo + pk] > 0.40: f0s.append(SR / (lo + pk))
    f0_cv = float(np.std(f0s) / max(np.mean(f0s), 1e-9)) if len(f0s) > 3 else 0.0
    blk = max(1, len(x) // 32); rms32 = np.sqrt(np.mean(x[: 32 * blk].reshape(32, blk) ** 2, axis=1))
    spark = "".join(BARS[i] for i in np.clip((rms32 / max(rms32.max(), 1e-9) * 7).astype(int), 0, 7))
    return spark, cv_act, f0_cv, float(np.clip(0.55 * (cv_act / 0.72) + 0.45 * (f0_cv / 0.22), 0.0, 1.0))

def grpo_ref(r: np.ndarray, lp_n: np.ndarray, lp_o: np.ndarray, lp_r: np.ndarray, eps: float = 0.2, beta: float = 0.04) -> tuple[np.ndarray, float, float, float]:
    adv = (r - r.mean()) / max(float(r.std(ddof=0)), 1e-12); rho, a2 = np.exp(lp_n - lp_o), adv[:, None]
    surr = np.minimum(rho * a2, np.clip(rho, 1.0 - eps, 1.0 + eps) * a2); diff = lp_r - lp_n; kl = np.exp(diff) - diff - 1.0
    return adv, float(np.mean(surr - beta * kl)), float(np.mean(kl)), float(np.mean(((a2 > 0) & (rho > 1.0 + eps)) | ((a2 < 0) & (rho < 1.0 - eps))))

def verify() -> int:
    y_bot, _ = load_wav([], "robot"); y_nat, _ = load_wav([], "natural")
    _, _, _, p_bot = prosody_features(y_bot); _, _, _, p_nat = prosody_features(y_nat)
    r_wer = np.array([0.96, 0.95, 0.92, 0.91, 0.90, 0.89])
    r_grd = 0.50 * r_wer + 0.50 * np.array([p_bot, p_bot * 1.05, p_nat, p_nat * 0.96, p_nat * 0.92, p_nat * 0.88]) - 0.45 * np.array([0.36, 0.32, 0.04, 0.05, 0.06, 0.07])
    lp = np.full((6, 4), -1.2); a_bad, _, kl0, _ = grpo_ref(r_wer, lp, lp, lp); a_ok, _, kl_pos, _ = grpo_ref(r_grd, lp, lp, lp + 0.2)
    ok = abs(float(a_ok.mean())) < 1e-12 and abs(float(a_ok.std()) - 1.0) < 1e-12 and abs(kl0) < 1e-12 and kl_pos > 0.0 and p_nat > p_bot + 0.3 and a_bad[0] > 0.0 and a_ok[2] > 0.0 > a_ok[0]
    print(f"[{'VERIFY PASS' if ok else 'VERIFY FAIL'}] Toy 09: KL(0)={kl0:.1e}, KL(+0.2)={kl_pos:.4f}, R_pros nat={p_nat:.2f}>bot={p_bot:.2f}, A_wer[0]={a_bad[0]:+.2f} -> A_grd[0]={a_ok[0]:+.2f}/[2]={a_ok[2]:+.2f}")
    return 0 if ok else 1

def main() -> int:
    ap = argparse.ArgumentParser(description="Toy 09: GRPO WER-only chanting vs prosody+KL guard.")
    ap.add_argument("--in", dest="in_wav", default=None); ap.add_argument("--out", default=str(Path(tempfile.gettempdir()) / "omni_toys" / "toy09"))
    ap.add_argument("--student", action="store_true"); ap.add_argument("--verify", action="store_true")
    ap.add_argument("--break", dest="break_mode", nargs="?", const="wer_only", default=None)
    args = ap.parse_args()
    if args.verify: return verify()
    if args.break_mode and args.break_mode not in BREAK_MODES and args.break_mode != "default":
        print(f"[ERROR] Unknown --break {args.break_mode!r}; expected one of {BREAK_MODES}", file=sys.stderr); return 2
    root = Path(__file__).resolve().parents[2]
    y_bot, s_bot = load_wav([root / "codes/chapters/ch10/audio/ch10_wer_reward_hacking_robotic.wav"], "robot")
    y_nat, s_nat = load_wav(([Path(args.in_wav)] if args.in_wav else []) + [root / "codes/chapters/ch10/audio/ch10_prosody_kl_guarded_natural.wav"], "natural")
    sp_bot, cv_bot, f0_bot, p_bot = prosody_features(y_bot); sp_nat, cv_nat, f0_nat, p_nat = prosody_features(y_nat)
    r_wer = np.array([0.96, 0.95, 0.92, 0.91, 0.90, 0.89])
    r_guard = 0.50 * r_wer + 0.50 * np.array([p_bot, p_bot * 1.05, p_nat, p_nat * 0.96, p_nat * 0.92, p_nat * 0.88]) - 0.45 * np.array([0.36, 0.32, 0.04, 0.05, 0.06, 0.07])
    lp_o = np.full((6, 4), -1.2)
    lp_n = lp_o + np.array([[-0.35, -0.10, 0.05, -0.30], [-0.25, 0.0, 0.10, -0.15], [0.35, 0.12, 0.05, 0.28], [0.10, 0.05, -0.05, 0.08], [0.02, -0.03, 0.04, 0.01], [-0.08, 0.02, -0.04, 0.03]])
    lp_r = lp_o + np.array([[0.25, 0.20, 0.18, 0.22], [0.15, 0.10, 0.12, 0.14], [-0.05, -0.04, -0.03, -0.02], [0.02, 0.01, -0.02, 0.03], [0.01, -0.01, 0.02, 0.0], [-0.03, 0.04, -0.02, 0.01]])
    adv_bad, _, _, _ = grpo_ref(r_wer, lp_n, lp_o, lp_r); adv_ok, j_ref, kl_ref, cf_ref = grpo_ref(r_guard, lp_n, lp_o, lp_r); st_msg = ""
    if args.student:
        if (root / "codes/chapters").is_dir() and str(root) not in sys.path: sys.path.insert(0, str(root))
        try:
            res = importlib.import_module("codes.chapters.ch10.student.stubs").todo_e10_11_grpo_group_advantage(r_guard, lp_n, lp_o, lp_r, eps_clip=0.2, beta_kl=0.04)
            ok = np.allclose(res["advantages"], adv_ok, atol=1e-4) and np.isclose(res["j_grpo"], j_ref, atol=1e-4) and np.isclose(res["mean_kl"], kl_ref, atol=1e-4) and np.isclose(res["clipped_frac"], cf_ref, atol=1e-4)
            st_msg = f"[GREEN STUDENT PASS] E13-01 GRPO 非等 logp 裁剪({cf_ref:.2f})与 KL({kl_ref:.4f})验收通过！" if ok else "[RED STUDENT CHECK] E13-01 裁剪或 KL 计算不匹配，运行 omni_lab.py check E13-01。"
        except NotImplementedError:
            st_msg = "[STUDENT TODO] 未实现 codes/chapters/ch10/student/stubs.py::todo_e10_11_grpo_group_advantage (E13-01)；填完后运行 python3 scripts/omni_lab.py check E13-01。"
        except ImportError:
            st_msg = "[STANDALONE] 脱离仓库运行，跳过 student 校验。"
    tracks = {"01_collapse_wer_only_robotic": y_bot, "02_ok_prosody_kl_guarded_natural": y_nat}
    gain = save_group(Path(args.out), tracks)
    print(f"=== Toy 09: GRPO 唯 WER 刷分念经 vs 韵律+KL 护栏 (gain={20*np.log10(gain):+.1f} dB) ===")
    if args.break_mode: print(f"  [BREAK MODE: wer_only] 唯 WER 奖励给机械念经 A={adv_bad[0]:+.2f} 正优势，护栏翻转至 {adv_ok[0]:+.2f}")
    print(f"  唯WER念经 ({s_bot}) |{sp_bot}| CV={cv_bot:.2f} f0_CV={f0_bot:.3f} R_pros={p_bot:.2f} A_wer={adv_bad[0]:+.2f} [RED]")
    print(f"  韵律+KL护 ({s_nat}) |{sp_nat}| CV={cv_nat:.2f} f0_CV={f0_nat:.3f} R_pros={p_nat:.2f} A_grd={adv_ok[2]:+.2f} (念经={adv_ok[0]:+.2f}) [GREEN]")
    if st_msg: print(f"  {st_msg}")
    print(f"  WAV输出: {args.out} (共 {len(tracks)} 段，-18 dBFS 共享增益)")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
