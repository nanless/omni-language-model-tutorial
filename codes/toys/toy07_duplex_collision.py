#!/usr/bin/env python3
"""Toy 07: Stereo full-duplex collision — backchannel cut, echo self-interrupt & AEC clean barge-in (<=120 lines)."""
from __future__ import annotations
import argparse, importlib, sys, tempfile, wave
from pathlib import Path
import numpy as np

SR = 16000


def load_voice(cands: list[Path], freq: float) -> tuple[np.ndarray, str]:
    for p in cands:
        if p.is_file():
            with wave.open(str(p), "rb") as wf:
                sr_in, ch = wf.getframerate(), wf.getnchannels()
                x = np.frombuffer(wf.readframes(wf.getnframes()), np.int16).astype(np.float64) / 32768.0
            x = x.reshape(-1, ch).mean(axis=1) if ch > 1 else x
            if sr_in != SR:
                x = np.interp(np.linspace(0, 1, int(round(len(x) * SR / sr_in)), endpoint=False), np.linspace(0, 1, len(x), endpoint=False), x)
            return x[: int(3.2 * SR)], p.name
    t = np.arange(int(3.2 * SR)) / SR
    return 0.45 * np.sin(2 * np.pi * freq * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 3.0 * t)), "builtin_fallback"


def save_stereo_group(out_dir: Path, tracks: dict[str, np.ndarray]) -> float:
    out_dir.mkdir(parents=True, exist_ok=True)
    fade = int(0.015 * SR)
    faded = {}
    for k, v in tracks.items():
        y = np.array(v, dtype=np.float64, copy=True)
        n = min(fade, len(y) // 2)
        if n > 0:
            r = (np.sin(np.linspace(0.0, np.pi / 2.0, n)) ** 2)[:, None]
            y[:n] *= r; y[-n:] *= r[::-1]
        faded[k] = y
    ref = next(iter(faded.values()))
    g = (10.0 ** (-18.0 / 20.0)) / max(float(np.sqrt(np.mean(ref ** 2))), 1e-9)
    g = min(g, 0.94 / max(max(float(np.max(np.abs(v))) for v in faded.values()), 1e-9))
    for name, y in faded.items():
        pcm = np.clip(np.round(y * g * 32767.0), -32767, 32767).astype(np.int16)
        with wave.open(str(out_dir / f"{name}.wav"), "wb") as wf:
            wf.setnchannels(2); wf.setsampwidth(2); wf.setframerate(SR); wf.writeframes(pcm.tobytes())
    return g


def score_ov(ev: dict[str, float]) -> float:
    return round(0.40 * float(np.clip((ev["duration_ms"] - 150) / 450, 0, 1)) + 0.25 * float(np.clip(ev["onset_slope_db_per_100ms"] / 15, 0, 1)) + 0.35 * (1 - ev["p_lexical_backchannel"]), 4)


def main() -> int:
    ap = argparse.ArgumentParser(description="Toy 07: Stereo full-duplex backchannel/echo collision vs AEC.")
    ap.add_argument("--in", dest="in_wav", default=None)
    ap.add_argument("--out", default=str(Path(tempfile.gettempdir()) / "omni_toys" / "toy07"))
    ap.add_argument("--student", action="store_true", help="Hook ch11 todo_e11_06_overlap_discrimination.")
    args = ap.parse_args()
    root = Path(__file__).resolve().parents[2]
    usr_cands = ([Path(args.in_wav)] if args.in_wav else []) + [
        root / "assets/audio/v2/hero/hero_zh_cafe_clean_3200ms.wav",
        root / "assets/audio/real_voice/downloaded/zh_female_clean.wav",
    ]
    sys_cands = [root / "assets/audio/real_voice/downloaded/zh_male_clean.wav", root / "assets/audio/real_voice/downloaded/zh_speaker_c_clean.wav"]
    usr_src, src_u = load_voice(usr_cands, 240.0)
    sys_src, src_s = load_voice(sys_cands, 150.0)
    n, bc_len = int(3.2 * SR), int(0.24 * SR)
    sys_raw, usr_track = np.resize(sys_src, n), np.zeros(n)
    usr_track[int(0.6 * SR) : int(0.6 * SR) + bc_len] = np.resize(usr_src, bc_len) * np.hanning(bc_len) * 0.85
    usr_track[int(2.3 * SR) : int(3.15 * SR)] = np.resize(usr_src, int(0.85 * SR)) * 1.15
    echo_d, echo_leak = int(0.025 * SR), np.zeros(n)
    echo_leak[int(1.4 * SR) : int(1.85 * SR)] = 0.48 * sys_raw[int(1.4 * SR) - echo_d : int(1.85 * SR) - echo_d]
    sys_naive = sys_raw.copy()
    for a, b in [(0.65, 1.15), (1.42, 1.95), (2.35, 3.20)]:
        sys_naive[int(a * SR) : int(b * SR)] *= 0.04
    events = {
        "backchannel": {"duration_ms": 220.0, "onset_slope_db_per_100ms": 4.0, "p_lexical_backchannel": 0.90, "snr_db": 18.0, "harmonicity": 0.78},
        "barge_in": {"duration_ms": 620.0, "onset_slope_db_per_100ms": 14.0, "p_lexical_backchannel": 0.05, "snr_db": 20.0, "harmonicity": 0.82},
    }
    st_msg = ""
    if args.student:
        if (root / "codes/chapters").is_dir() and str(root) not in sys.path:
            sys.path.insert(0, str(root))
        try:
            res = importlib.import_module("codes.chapters.ch11.student.stubs").todo_e11_06_overlap_discrimination(events)
            ok = res["backchannel"]["decision"] != res["barge_in"]["decision"]
            st_msg = "[GREEN STUDENT PASS] E09-06 重叠判别器验收通过，成功区分回馈词与真实抢话！" if ok else "[RED STUDENT CHECK] E09-06 判别结果异常，运行 omni_lab.py check E09-06。"
        except NotImplementedError:
            st_msg = "[STUDENT TODO] 未实现 codes/chapters/ch11/student/stubs.py::todo_e11_06_overlap_discrimination (E09-06)；填完后运行 python3 scripts/omni_lab.py check E09-06。"
        except ImportError:
            st_msg = "[STANDALONE] 脱离仓库运行，跳过 student 校验。"
    sys_aec, cut, ramp = sys_raw.copy(), int(2.35 * SR), int(0.05 * SR)
    sys_aec[cut : cut + ramp] *= np.linspace(1.0, 0.0, ramp); sys_aec[cut + ramp :] = 0.0
    tracks = {"01_collapse_naive_vad_echo_cut": np.stack([usr_track + echo_leak, sys_naive], axis=1), "02_ok_aec_duplex_clean_bargein": np.stack([usr_track, sys_aec], axis=1)}
    gain = save_stereo_group(Path(args.out), tracks)
    print(f"=== Toy 07: 双声道全双工碰撞 (L=用户 {src_u}, R=助手 {src_s}, gain={20*np.log10(gain):+.1f} dB) ===")
    print("  时间轴 (0~3.2s): 0.6s[嗯-回馈]   1.4s[回声泄漏]   2.3s[真抢话===]")
    print("  朴素VAD无AEC  :  ████[误停!]████[自打断!]████[停]  [RED COLLAPSE] 误停2次")
    print(f"  AEC+重叠判别  :  ████████████████████████[干净让话] [GREEN OK]     S_bc={score_ov(events['backchannel']):.2f}<0.5<S_bi={score_ov(events['barge_in']):.2f}")
    if st_msg:
        print(f"  {st_msg}")
    print(f"  双声道WAV输出: {args.out} (佩戴耳机听左=用户/右=AI，共 {len(tracks)} 段)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
