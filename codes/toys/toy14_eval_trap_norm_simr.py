#!/usr/bin/env python3
"""Toy 14: Ch15 evaluation traps — asymmetric normalizer ghost WER, >100% silence loop & SIM-r vs SIM-o (<=120 lines)."""
from __future__ import annotations
import argparse, importlib, re, sys, tempfile, wave
from pathlib import Path
import numpy as np

SR = 16000


def load_wav(cands: list[Path], mode: str) -> tuple[np.ndarray, str]:
    for p in cands:
        if p.is_file():
            with wave.open(str(p), "rb") as wf:
                sr_in, ch = wf.getframerate(), wf.getnchannels()
                x = np.frombuffer(wf.readframes(wf.getnframes()), np.int16).astype(np.float64) / 32768.0
            x = x.reshape(-1, ch).mean(axis=1) if ch > 1 else x
            if sr_in != SR:
                x = np.interp(np.linspace(0, 1, int(round(len(x) * SR / sr_in)), endpoint=False), np.linspace(0, 1, len(x), endpoint=False), x)
            return x[: int(3.2 * SR)], p.name
    t = np.arange(int(2.4 * SR)) / SR
    if mode == "sil":
        y = np.random.default_rng(14).normal(0, 0.002, len(t)); y[: int(0.35 * SR)] += 0.35 * np.sin(2 * np.pi * 210 * t[: int(0.35 * SR)])
        return y, "builtin_silence"
    return 0.40 * np.sin(2 * np.pi * 220 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 2.6 * t)), "builtin_hero"


def save_group(out_dir: Path, tracks: dict[str, np.ndarray]) -> float:
    out_dir.mkdir(parents=True, exist_ok=True)
    fade, faded = int(0.015 * SR), {}
    for k, v in tracks.items():
        y = np.array(v, dtype=np.float64, copy=True); n = min(fade, len(y) // 2)
        if n > 0:
            r = np.sin(np.linspace(0.0, np.pi / 2.0, n)) ** 2; y[:n] *= r; y[-n:] *= r[::-1]
        faded[k] = y
    ref = next(iter(faded.values()))
    g = min((10.0 ** (-18.0 / 20.0)) / max(float(np.sqrt(np.mean(ref ** 2))), 1e-9), 0.94 / max(max(float(np.max(np.abs(v))) for v in faded.values()), 1e-9))
    for name, y in faded.items():
        pcm = np.clip(np.round(y * g * 32767.0), -32767, 32767).astype(np.int16)
        with wave.open(str(out_dir / f"{name}.wav"), "wb") as wf:
            wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(SR); wf.writeframes(pcm.tobytes())
    return g


def lev_wer(ref: list[str], hyp: list[str]) -> tuple[int, int, int, int, float]:
    m, n = len(ref), len(hyp)
    dp, bp = np.zeros((m + 1, n + 1), dtype=int), np.zeros((m + 1, n + 1), dtype=int)
    dp[:, 0], bp[1:, 0], dp[0, :], bp[0, 1:] = np.arange(m + 1), 2, np.arange(n + 1), 3
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if ref[i - 1] == hyp[j - 1]: dp[i, j], bp[i, j] = dp[i - 1, j - 1], 0
            else:
                cs, cd, ci = dp[i - 1, j - 1] + 1, dp[i - 1, j] + 1, dp[i, j - 1] + 1
                dp[i, j], bp[i, j] = (cs, 1) if cs <= cd and cs <= ci else ((cd, 2) if cd <= ci else (ci, 3))
    i, j, nc, ns, nd, ni = m, n, 0, 0, 0, 0
    while i > 0 or j > 0:
        c = bp[i, j]
        if c == 0: nc += 1; i -= 1; j -= 1
        elif c == 1: ns += 1; i -= 1; j -= 1
        elif c == 2: nd += 1; i -= 1
        else: ni += 1; j -= 1
    return nc, ns, nd, ni, (0.0 if m == 0 else (ns + nd + ni) / m)


def sim_o_r(alpha: float, gamma: float, eta: float, beta: float) -> tuple[float, float]:
    dg = float(np.sqrt(gamma ** 2 + eta ** 2 + beta ** 2))
    return gamma / dg, (alpha * gamma + beta ** 2) / (float(np.sqrt(alpha ** 2 + beta ** 2)) * dg)


def main() -> int:
    ap = argparse.ArgumentParser(description="Toy 14: Ch15 evaluation traps (normalizer, >100% WER, SIM-r vs SIM-o).")
    ap.add_argument("--in", dest="in_wav", default=None)
    ap.add_argument("--out", default=str(Path(tempfile.gettempdir()) / "omni_toys" / "toy14"))
    ap.add_argument("--student", action="store_true", help="Hook ch14 todo_e14_01_levenshtein_wer_cer.")
    args = ap.parse_args()
    root = Path(__file__).resolve().parents[2]
    x_hero, s_hero = load_wav(([Path(args.in_wav)] if args.in_wav else []) + [root / "assets/audio/v2/hero/hero_zh_cafe_clean_3200ms.wav"], "hero")
    x_sil, s_sil = load_wav([root / "codes/chapters/ch05/audio/ch05_silence_halluc_trigger.wav"], "sil")
    sil_pct = float(np.mean(np.sqrt(np.mean(x_sil[: (len(x_sil) // 320) * 320].reshape(-1, 320) ** 2, axis=1)) < 0.015) * 100.0)
    norm_en = lambda s: re.sub(r"[^a-z0-9\s]", "", s.lower()).split()
    ref_raw, hyp_raw = "Cancel Order #42, please!", "cancel order 42 please"
    wer_asym, wer_sym = lev_wer(ref_raw.split(), norm_en(hyp_raw))[4], lev_wer(norm_en(ref_raw), norm_en(hyp_raw))[4]
    r_loop = ["please", "cancel", "order"]
    h_loop = ["please", "cancel", "order", "thank", "you", "thank", "you", "thank", "you"]
    nc, ns, nd, ni, wer_loop = lev_wer(r_loop, h_loop)
    sim_o_a, sim_r_a = sim_o_r(0.92, 0.72, 0.55, 0.15)
    sim_o_b, sim_r_b = sim_o_r(0.68, 0.58, 0.55, 0.75)
    st_msg = ""
    if args.student:
        if (root / "codes/chapters").is_dir() and str(root) not in sys.path:
            sys.path.insert(0, str(root))
        try:
            res = importlib.import_module("codes.chapters.ch14.student.stubs").todo_e14_01_levenshtein_wer_cer(r_loop, h_loop)
            ok = (res["n_ref"] == 3 and res["n_correct"] == nc and res["n_sub"] == ns and res["n_del"] == nd
                  and res["n_ins"] == ni and np.isclose(res["error_rate"], wer_loop, atol=1e-6))
            st_msg = f"[GREEN STUDENT PASS] E15-01 Levenshtein WER 精确验收通过 (N_I={ni}, WER={wer_loop*100:.1f}%)！" if ok else "[RED STUDENT CHECK] E15-01 对齐统计不符，运行 omni_lab.py check E15-01。"
        except NotImplementedError:
            st_msg = "[STUDENT TODO] 未实现 codes/chapters/ch14/student/stubs.py::todo_e14_01_levenshtein_wer_cer (E15-01)；填完后运行 python3 scripts/omni_lab.py check E15-01。"
        except ImportError:
            st_msg = "[STANDALONE] 脱离仓库运行，跳过 student 校验。"
    colored = np.fft.irfft(np.fft.rfft(x_hero) * (np.fft.rfftfreq(len(x_hero), 1.0 / SR) <= 3200.0), n=len(x_hero))
    tracks = {"01_hero_clean_ref": x_hero, "02_silence_halluc_trigger": x_sil, "03_vocoder_colored_sim_trap": colored}
    gain = save_group(Path(args.out), tracks)
    print(f"=== Toy 14: 评测三大陷阱 — 归一化幽灵 WER / 静音复读 >100% / SIM-r 染色反转 (gain={20*np.log10(gain):+.1f} dB) ===")
    print(f"  陷阱1 单边归一化 | 仅洗hyp幽灵WER={wer_asym*100:5.1f}% [RED] vs 双边同口径WER={wer_sym*100:4.1f}% [GREEN]")
    print(f"  陷阱2 静音复读   | {s_sil} 静音占比={sil_pct:4.1f}% -> 插入N_I={ni}/ref=3 拉爆WER={wer_loop*100:5.1f}% > 100% [RED]")
    print(f"  陷阱3 声码器共偏 | SIM-r: 劣质重染色B({sim_r_b:.3f}) > 冠军A({sim_r_a:.3f}) [RED 反转!] | SIM-o: A({sim_o_a:.3f}) > B({sim_o_b:.3f}) [GREEN 扶正!]")
    if st_msg:
        print(f"  {st_msg}")
    print(f"  WAV输出: {args.out} (主源={s_hero}, 共 {len(tracks)} 段，-18 dBFS 共享增益)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
