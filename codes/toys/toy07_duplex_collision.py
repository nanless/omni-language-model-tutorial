#!/usr/bin/env python3
"""Toy 07: Stereo full-duplex collision — Eq. (9-5) dynamic HOLD vs YIELD & naive VAD cut (<=118 lines)."""
from __future__ import annotations
import argparse, importlib, sys, tempfile, wave
from pathlib import Path
import numpy as np

SR, BREAK_MODES = 16000, ("naive_vad",)

def load_stereo(path: Path | None, mode: str) -> tuple[np.ndarray, str]:
    if path and path.is_file():
        with wave.open(str(path), "rb") as wf:
            sr_in, ch = wf.getframerate(), wf.getnchannels()
            x = np.frombuffer(wf.readframes(wf.getnframes()), np.int16).astype(np.float64) / 32768.0
        x = x.reshape(-1, ch)[:, :2] if ch >= 2 else np.stack([x, np.zeros_like(x)], axis=1)
        if sr_in != SR:
            t0, t1 = np.linspace(0, 1, len(x), endpoint=False), np.linspace(0, 1, int(round(len(x) * SR / sr_in)), endpoint=False)
            x = np.stack([np.interp(t1, t0, x[:, 0]), np.interp(t1, t0, x[:, 1])], axis=1)
        return x[: int(6.8 * SR)], path.name
    t = np.arange(int(3.6 * SR)) / SR; sys_tr = 0.35 * np.sin(2 * np.pi * 165 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 2.5 * t))
    usr_tr, s0 = np.zeros_like(t), int(1.0 * SR)
    if mode == "bc":
        d = int(0.28 * SR); usr_tr[s0 : s0 + d] = 0.25 * np.sin(2 * np.pi * 230 * np.arange(d) / SR) * np.hanning(d)
    else:
        d = int(1.10 * SR); usr_tr[s0 : s0 + d] = 0.42 * np.sin(2 * np.pi * 260 * np.arange(d) / SR); sys_tr[s0 + int(0.18 * SR) :] *= 0.02
    return np.stack([usr_tr, sys_tr], axis=1), f"builtin_{mode}"

def save_stereo_group(out_dir: Path, tracks: dict[str, np.ndarray]) -> float:
    out_dir.mkdir(parents=True, exist_ok=True); fade, faded = int(0.015 * SR), {}
    for k, v in tracks.items():
        y, n = np.array(v, dtype=np.float64, copy=True), min(fade, len(v) // 2)
        if n > 0: r = (np.sin(np.linspace(0.0, np.pi / 2.0, n)) ** 2)[:, None]; y[:n] *= r; y[-n:] *= r[::-1]
        faded[k] = y
    g = min((10.0 ** (-18.0 / 20.0)) / max(float(np.sqrt(np.mean(next(iter(faded.values())) ** 2))), 1e-9), 0.94 / max(max(float(np.max(np.abs(v))) for v in faded.values()), 1e-9))
    for name, y in faded.items():
        pcm = np.clip(np.round(y * g * 32767.0), -32767, 32767).astype(np.int16)
        with wave.open(str(out_dir / f"{name}.wav"), "wb") as wf: wf.setnchannels(2); wf.setsampwidth(2); wf.setframerate(SR); wf.writeframes(pcm.tobytes())
    return g

def measure_overlap(stereo: np.ndarray, p_lex: float) -> tuple[dict[str, float], float]:
    win = int(0.02 * SR); nf = len(stereo) // win
    rms_u = np.sqrt(np.mean(stereo[: nf * win, 0].reshape(nf, win) ** 2, axis=1))
    rms_s = np.sqrt(np.mean(stereo[: nf * win, 1].reshape(nf, win) ** 2, axis=1))
    act_u = rms_u > 0.015; idx = np.where(act_u)[0]
    dur_ms, ov_ms, slope = float(len(idx) * 20.0), float(np.sum(act_u & (rms_s > 0.015)) * 20.0), 0.0
    if len(idx):
        f0 = int(idx[0]); db_u = 20.0 * np.log10(rms_u + 1e-4)
        slope = float(np.clip(np.max(db_u[f0 : min(nf, f0 + 5)]) - max(float(db_u[max(0, f0 - 1)]), -30.0), 0.0, 24.0))
    return {"duration_ms": dur_ms, "onset_slope_db_per_100ms": round(slope, 2), "p_lexical_backchannel": p_lex, "snr_db": 18.0, "harmonicity": 0.80}, ov_ms

def score_ov(ev: dict[str, float]) -> float:
    dur, slp = float(np.clip((ev["duration_ms"] - 250.0) / 350.0, 0.0, 1.0)), float(np.clip((ev["onset_slope_db_per_100ms"] - 6.0) / 14.0, 0.0, 1.0))
    return round(0.40 * dur + 0.25 * slp + 0.35 * (1.0 - float(np.clip(ev["p_lexical_backchannel"], 0.0, 1.0))), 4)

def apply_naive_vad(stereo: np.ndarray) -> np.ndarray:
    out, win = stereo.copy(), int(0.02 * SR)
    for i in range(len(out) // win):
        s = i * win
        if float(np.sqrt(np.mean(out[s : s + win, 0] ** 2))) > 0.015: out[s : min(len(out), s + int(0.65 * SR)), 1] *= 0.04
    return out

def verify() -> int:
    s0 = score_ov({"duration_ms": 250.0, "onset_slope_db_per_100ms": 6.0, "p_lexical_backchannel": 1.0})
    s1 = score_ov({"duration_ms": 600.0, "onset_slope_db_per_100ms": 20.0, "p_lexical_backchannel": 0.0})
    sm = score_ov({"duration_ms": 425.0, "onset_slope_db_per_100ms": 13.0, "p_lexical_backchannel": 0.5})
    bc, _ = load_stereo(None, "bc"); cut = apply_naive_vad(bc)
    e_drop = 1.0 - float(np.mean(cut[:, 1] ** 2) / max(np.mean(bc[:, 1] ** 2), 1e-12))
    ok = s0 == 0.0 and s1 == 1.0 and abs(sm - 0.5) < 1e-9 and e_drop > 0.10
    print(f"[{'VERIFY PASS' if ok else 'VERIFY FAIL'}] Toy 07: Eq(9-5) S0={s0}, Smid={sm}, S1={s1}, naive_VAD_energy_drop={e_drop*100:.1f}%")
    return 0 if ok else 1

def main() -> int:
    ap = argparse.ArgumentParser(description="Toy 07: Stereo full-duplex Eq. (9-5) HOLD vs YIELD & naive VAD cut.")
    ap.add_argument("--in", dest="in_wav", default=None); ap.add_argument("--out", default=str(Path(tempfile.gettempdir()) / "omni_toys" / "toy07"))
    ap.add_argument("--student", action="store_true"); ap.add_argument("--verify", action="store_true")
    ap.add_argument("--break", dest="break_mode", nargs="?", const="naive_vad", default=None)
    args = ap.parse_args()
    if args.verify: return verify()
    if args.break_mode and args.break_mode not in BREAK_MODES and args.break_mode != "default":
        print(f"[ERROR] Unknown --break {args.break_mode!r}; expected one of {BREAK_MODES}", file=sys.stderr); return 2
    root = Path(__file__).resolve().parents[2]
    bc_st, src_bc = load_stereo(root / "assets/audio/v2/scenes/duplex_backchannel_hold_stereo.wav", "bc")
    bi_st, src_bi = load_stereo(Path(args.in_wav) if args.in_wav else root / "assets/audio/v2/scenes/duplex_bargein_yield_stereo.wav", "bi")
    (ev_bc, ov_bc), (ev_bi, ov_bi) = measure_overlap(bc_st, 0.90), measure_overlap(bi_st, 0.05)
    s_bc, s_bi = score_ov(ev_bc), score_ov(ev_bi); d_bc, d_bi, st_msg = ("YIELD" if s_bc >= 0.55 else "HOLD"), ("YIELD" if s_bi >= 0.55 else "HOLD"), ""
    if args.student:
        if (root / "codes/chapters").is_dir() and str(root) not in sys.path: sys.path.insert(0, str(root))
        events = {"backchannel": ev_bc, "barge_in": ev_bi, "side_talk": {**ev_bi, "snr_db": 1.5}, "ambient_noise": {**ev_bi, "harmonicity": 0.20}}
        try:
            res = importlib.import_module("codes.chapters.ch11.student.stubs").todo_e11_06_overlap_discrimination(events)
            ok = (res["backchannel"]["decision"] == "CONTINUE_DUAL" and res["barge_in"]["decision"] == "YIELD_AND_ROLLBACK"
                  and res["side_talk"]["decision"] == "IGNORE" and res["ambient_noise"]["decision"] == "IGNORE"
                  and np.isclose(res["backchannel"]["bargein_score"], s_bc, atol=1e-3) and np.isclose(res["barge_in"]["bargein_score"], s_bi, atol=1e-3))
            st_msg = "[GREEN STUDENT PASS] E09-06 式(9-5)四类重叠判别器数值与决策全部验收通过！" if ok else "[RED STUDENT CHECK] E09-06 判别得分或门控不符，运行 omni_lab.py check E09-06。"
        except NotImplementedError:
            st_msg = "[STUDENT TODO] 未实现 codes/chapters/ch11/student/stubs.py::todo_e11_06_overlap_discrimination (E09-06)；填完后运行 python3 scripts/omni_lab.py check E09-06。"
        except ImportError:
            st_msg = "[STANDALONE] 脱离仓库运行，跳过 student 校验。"
    tracks = {"01_collapse_naive_vad_bc_cut": apply_naive_vad(bc_st), "02_ok_duplex_backchannel_hold": bc_st, "03_ok_duplex_bargein_yield": bi_st}
    gain = save_stereo_group(Path(args.out), tracks)
    print(f"=== Toy 07: 双声道全双工式(9-5)动态判定 HOLD vs YIELD (gain={20*np.log10(gain):+.1f} dB) ===")
    if args.break_mode: print(f"  [BREAK MODE: naive_vad] 朴素能量VAD遇到回馈词(S={s_bc:.4f}<0.55)误将助手通道衰减至 4%")
    print(f"  回馈 ({src_bc}): dur={ev_bc['duration_ms']:.0f}ms, ov={ov_bc:.0f}ms -> S={s_bc:.4f} => [{d_bc}] | 抢话 ({src_bi}): dur={ev_bi['duration_ms']:.0f}ms, ov={ov_bi:.0f}ms -> S={s_bi:.4f} => [{d_bi}]")
    if st_msg: print(f"  {st_msg}")
    print(f"  双声道WAV输出: {args.out} (左=用户 / 右=助手，共 {len(tracks)} 段)")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
