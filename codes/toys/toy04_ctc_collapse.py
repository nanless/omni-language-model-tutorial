#!/usr/bin/env python3
"""Toy 04: CTC greedy collapse vs prefix DP & VAD-gated silence loop suppression (<=118 lines)."""
from __future__ import annotations
import argparse, importlib, itertools, sys, tempfile, wave
from pathlib import Path
import numpy as np

SR, VOCAB, BREAK_MODES = 16000, ["<blk>", "你", "好"], ("greedy_blank", "silence_loop")

def load_audio(in_wav: str | None) -> tuple[np.ndarray, str]:
    root = Path(__file__).resolve().parents[2]
    for p in ([Path(in_wav)] if in_wav else []) + [root / "codes/chapters/ch05/audio/ch05_silence_halluc_trigger.wav", root / "assets/audio/v2/hero/hero_zh_cafe_clean_3200ms.wav", root / "assets/audio/real_voice/downloaded/zh_female_clean.wav"]:
        if p.is_file():
            with wave.open(str(p), "rb") as wf:
                sr_in, ch = wf.getframerate(), wf.getnchannels()
                x = np.frombuffer(wf.readframes(wf.getnframes()), np.int16).astype(np.float64) / 32768.0
            x = x.reshape(-1, ch).mean(axis=1) if ch > 1 else x
            if sr_in != SR: x = np.interp(np.linspace(0, 1, int(round(len(x) * SR / sr_in)), endpoint=False), np.linspace(0, 1, len(x), endpoint=False), x)
            return x[: int(3.0 * SR)], p.name
    t = np.arange(int(0.8 * SR)) / SR
    return np.concatenate([0.42 * np.sin(2 * np.pi * 240 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 3.5 * t)), np.random.default_rng(4).normal(0.0, 0.004, int(1.6 * SR))]), "builtin_silence_trigger"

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

def ctc_decode(probs: np.ndarray) -> tuple[list[int], float, list[int], float]:
    raw = [int(np.argmax(r)) for r in probs]; gp = float(np.prod([probs[t, raw[t]] for t in range(len(probs))]))
    gt = [tok for i, tok in enumerate(raw) if tok != 0 and (i == 0 or tok != raw[i - 1])]
    beams: dict[tuple[int, ...], tuple[float, float]] = {(): (1.0, 0.0)}
    for row in probs:
        nxt: dict[tuple[int, ...], list[float]] = {}
        for pf, (pb, pnb) in beams.items():
            tot = pb + pnb; nxt.setdefault(pf, [0.0, 0.0])[0] += tot * float(row[0])
            for c in range(1, len(row)):
                p = float(row[c])
                if pf and pf[-1] == c: nxt.setdefault(pf, [0.0, 0.0])[1] += pnb * p; nxt.setdefault(pf + (c,), [0.0, 0.0])[1] += pb * p
                else: nxt.setdefault(pf + (c,), [0.0, 0.0])[1] += tot * p
        beams = {k: (v[0], v[1]) for k, v in sorted(nxt.items(), key=lambda kv: sum(kv[1]), reverse=True)[:16]}
    best, (bp, bn) = max(beams.items(), key=lambda kv: sum(kv[1]))
    return gt, gp, list(best), bp + bn

def vad_couple_audio(x: np.ndarray, hop: int = 320) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, float]:
    nf = max(1, len(x) // hop); e = np.array([float(np.sqrt(np.mean(x[i * hop : (i + 1) * hop] ** 2))) for i in range(nf)])
    vad = e > max(0.02, 0.12 * float(e.max()))
    sil_s = min(len(x), (int(np.where(vad)[0][-1]) + 1 if np.any(vad) else nf // 2 + 1) * hop)
    if len(x) - sil_s < int(0.45 * SR):
        x = np.concatenate([x, np.random.default_rng(4).normal(0.0, 0.004, int(1.2 * SR))])
        vad = np.concatenate([vad, np.zeros(int(1.2 * SR) // hop, dtype=bool)])
    gate = np.pad(np.repeat(vad.astype(float), hop), (0, max(0, len(x) - len(vad) * hop)), mode="edge")[: len(x)]
    k_sm = np.hanning(320); k_sm /= k_sm.sum(); gated = x * (0.05 + 0.95 * np.convolve(gate, k_sm, mode="same"))
    syll_n = min(int(0.22 * SR), max(160, sil_s)); syll = x[max(0, sil_s - syll_n) : sil_s] * np.hanning(syll_n)
    halluc, tail = x.copy(), len(x) - sil_s; loops = max(1, tail // syll_n)
    halluc[sil_s:] += np.tile(syll, loops + 1)[:tail] * 0.85
    att_db = float(20 * np.log10(max(float(np.sqrt(np.mean(gated[sil_s:] ** 2))), 1e-9) / max(float(np.sqrt(np.mean(x[sil_s:] ** 2))), 1e-9)))
    return x, halluc, gated, loops, att_db

def verify() -> int:
    probs = np.array([[0.50, 0.35, 0.15], [0.50, 0.35, 0.15], [0.10, 0.80, 0.10], [0.46, 0.10, 0.44], [0.48, 0.08, 0.44]])
    g_tok, _, dp_tok, dp_p = ctc_decode(probs); brute: dict[tuple[int, ...], float] = {}
    for path in itertools.product(range(3), repeat=5):
        col = tuple(c for i, c in enumerate(path) if c != 0 and (i == 0 or c != path[i - 1]))
        brute[col] = brute.get(col, 0.0) + float(np.prod([probs[t, path[t]] for t in range(5)]))
    b_tok, b_p = max(brute.items(), key=lambda kv: kv[1])
    t = np.arange(int(0.8 * SR)) / SR
    _, _, _, _, att_db = vad_couple_audio(np.concatenate([0.4 * np.sin(2 * np.pi * 240 * t), np.random.default_rng(4).normal(0.0, 0.005, int(1.2 * SR))]))
    ok = list(b_tok) == dp_tok and abs(b_p - dp_p) < 1e-9 and len(g_tok) < len(dp_tok) and att_db < -12.0
    print(f"[{'VERIFY PASS' if ok else 'VERIFY FAIL'}] Toy 04: DP={dp_tok}({dp_p:.6f}) == brute({b_p:.6f}), greedy={g_tok}, vad_att={att_db:.1f}dB")
    return 0 if ok else 1

def main() -> int:
    ap = argparse.ArgumentParser(description="Toy 04: CTC greedy collapse vs DP marginal & VAD silence gate.")
    ap.add_argument("--in", dest="in_wav", default=None); ap.add_argument("--out", default=str(Path(tempfile.gettempdir()) / "omni_toys" / "toy04"))
    ap.add_argument("--student", action="store_true"); ap.add_argument("--verify", action="store_true")
    ap.add_argument("--break", dest="break_mode", nargs="?", const="greedy_blank", default=None)
    args = ap.parse_args()
    if args.verify: return verify()
    if args.break_mode and args.break_mode not in BREAK_MODES and args.break_mode != "default":
        print(f"[ERROR] Unknown --break {args.break_mode!r}; expected one of {BREAK_MODES}", file=sys.stderr); return 2
    probs = np.array([[0.50, 0.35, 0.15], [0.50, 0.35, 0.15], [0.10, 0.80, 0.10], [0.46, 0.10, 0.44], [0.48, 0.08, 0.44]])
    g_tok, g_p, dp_tok, dp_p = ctc_decode(probs); st_msg = ""
    if args.student:
        root = Path(__file__).resolve().parents[2]
        if (root / "codes/chapters").is_dir() and str(root) not in sys.path: sys.path.insert(0, str(root))
        try:
            res = importlib.import_module("codes.chapters.ch05.student.stubs").todo_e05_02_ctc_prefix_marginal(np.log(probs), blank=0, beam_width=4)
            ok = list(res.get("beam_best_tokens", res.get("marginal_tokens", []))) == dp_tok
            st_msg = "[GREEN STUDENT PASS] E04-02 CTC 前缀边际和验收通过！" if ok else "[RED STUDENT CHECK] E04-02 前缀结果不一致，运行 omni_lab.py check E04-02。"
        except NotImplementedError:
            st_msg = "[STUDENT TODO] 未实现 codes/chapters/ch05/student/stubs.py::todo_e05_02_ctc_prefix_marginal (E04-02)；填完后运行 python3 scripts/omni_lab.py check E04-02。"
        except ImportError:
            st_msg = "[STANDALONE] 脱离仓库运行，跳过 student 校验。"
    x_raw, src = load_audio(args.in_wav); ref, halluc, gated, loops, att_db = vad_couple_audio(x_raw)
    tracks = {"01_ref_speech_silence": ref, "02_collapse_silence_hallucination_loop": halluc, "03_ok_ctc_dp_vad_gated": gated}
    gain = save_group(Path(args.out), tracks)
    g_s, d_s = "".join(VOCAB[i] for i in g_tok) or "<空>", "".join(VOCAB[i] for i in dp_tok) or "<空>"
    print(f"=== Toy 04: CTC 贪心塌缩 vs 前向 DP + 能量 VAD 静音门控 (src={src}, gain={20*np.log10(gain):+.1f} dB) ===")
    if args.break_mode:
        bm = "greedy_blank" if args.break_mode == "default" else args.break_mode
        print(f"  [BREAK MODE: {bm}] 贪心漏字 '{g_s}'(p={g_p:.4f}) vs DP '{d_s}'(p={dp_p:.4f}), 无门控静音复读 {loops} 次")
    print(f"  无门控贪心 -> '{g_s}' (p={g_p:.4f}) [RED] | DP+VAD门控 -> '{d_s}' (p={dp_p:.4f}, 静音抑制 {att_db:+.1f}dB) [GREEN]")
    if st_msg: print(f"  {st_msg}")
    print(f"  WAV输出: {args.out} (共 {len(tracks)} 段，-18 dBFS 共享增益)")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
