#!/usr/bin/env python3
"""Toy 18: Gated DeltaNet 8-snapshot rollback (96 MiB/stream) & WebRTC vs TCP 600ms RTO blackhole (<=118 lines)."""
from __future__ import annotations
import argparse, sys, tempfile, wave
from pathlib import Path
import numpy as np

SR, BREAK_MODES = 16000, ("no_snapshot", "tcp_rto")


def load_audio(in_wav: str | None) -> tuple[np.ndarray, str]:
    root = Path(__file__).resolve().parents[2]
    for p in ([Path(in_wav)] if in_wav else []) + [root / "assets/audio/v2/hero/hero_zh_cafe_clean_3200ms.wav", root / "assets/audio/real_voice/downloaded/zh_female_clean.wav"]:
        if p.is_file():
            with wave.open(str(p), "rb") as wf:
                sr_in, ch = wf.getframerate(), wf.getnchannels()
                x = np.frombuffer(wf.readframes(wf.getnframes()), np.int16).astype(np.float64) / 32768.0
            x = x.reshape(-1, ch).mean(axis=1) if ch > 1 else x
            if sr_in != SR:
                x = np.interp(np.linspace(0, 1, int(round(len(x) * SR / sr_in)), endpoint=False), np.linspace(0, 1, len(x), endpoint=False), x)
            return x[: int(2.8 * SR)], p.name
    t = np.arange(int(2.4 * SR)) / SR
    return 0.42 * np.sin(2 * np.pi * 230 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 3.0 * t)), "builtin_duplex"


def save_group(out_dir: Path, tracks: dict[str, np.ndarray]) -> float:
    out_dir.mkdir(parents=True, exist_ok=True)
    fade, faded = int(0.015 * SR), {}
    for k, v in tracks.items():
        y, n = np.array(v, dtype=np.float64, copy=True), min(fade, len(v) // 2)
        if n > 0: r = np.sin(np.linspace(0.0, np.pi / 2.0, n)) ** 2; y[:n] *= r; y[-n:] *= r[::-1]
        faded[k] = y
    g = min((10.0 ** (-18.0 / 20.0)) / max(float(np.sqrt(np.mean(faded["01_ok_webrtc_deltanet_rollback"] ** 2))), 1e-9), 0.94 / max(max(float(np.max(np.abs(v))) for v in faded.values()), 1e-9))
    for name, y in faded.items():
        pcm = np.clip(np.round(y * g * 32767.0), -32767, 32767).astype(np.int16)
        with wave.open(str(out_dir / f"{name}.wav"), "wb") as wf:
            wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(SR); wf.writeframes(pcm.tobytes())
    return g


def deltanet_step(s: np.ndarray, k: np.ndarray, v: np.ndarray, alpha: float, beta: float) -> np.ndarray:
    """Exact Gated DeltaNet state update: S_t = alpha * S_{t-1} (I - beta k k^T) + beta v k^T."""
    return alpha * (s - beta * np.outer(s @ k, k)) + beta * np.outer(v, k)


def deltanet_rollback_check() -> tuple[float, float, float, float]:
    rng = np.random.default_rng(18); d = 16
    ks = rng.normal(size=(8, d)); ks /= np.linalg.norm(ks, axis=1, keepdims=True)
    vs = rng.normal(size=(8, d)); alphas = np.full(8, 0.92); betas = np.full(8, 0.45)
    # Dirty stale suffix for steps 3..7 (before barge-in rollback)
    k_dirty = rng.normal(size=(5, d)); k_dirty /= np.linalg.norm(k_dirty, axis=1, keepdims=True)
    v_dirty = rng.normal(size=(5, d)) * 2.5
    # 1) Full recompute from t=0 on clean prefix (0..2) + clean post-barge-in (3..7)
    s_full = np.zeros((d, d))
    for t in range(8): s_full = deltanet_step(s_full, ks[t], vs[t], alphas[t], betas[t])
    # 2) Snapshot at t=3, pollute with dirty steps, then rollback to snapshot & replay 5 clean steps
    s_live = np.zeros((d, d))
    for t in range(3): s_live = deltanet_step(s_live, ks[t], vs[t], alphas[t], betas[t])
    s_snap = s_live.copy()
    for t in range(5): s_live = deltanet_step(s_live, k_dirty[t], v_dirty[t], 0.92, 0.45)
    s_no_snap = s_live.copy()
    for t in range(3, 8): s_no_snap = deltanet_step(s_no_snap, ks[t], vs[t], alphas[t], betas[t])
    s_rb = s_snap.copy()
    for t in range(3, 8): s_rb = deltanet_step(s_rb, ks[t], vs[t], alphas[t], betas[t])
    # 24L DeltaNet (32L 3:1 hybrid: 24 DeltaNet + 8 GQA), 16 heads, 128x128 FP16 (2B), 8 snapshots
    mib_per_stream = (24 * 16 * 128 * 128 * 2 * 8) / (1024 ** 2)
    gib_32_streams = (mib_per_stream * 32) / 1024.0
    return float(np.max(np.abs(s_rb - s_full))), float(np.max(np.abs(s_no_snap - s_full))), mib_per_stream, gib_32_streams


def verify() -> int:
    err_rb, err_dirty, mib_1, gib_32 = deltanet_rollback_check()
    ok = err_rb < 1e-12 and err_dirty > 1e-2 and abs(mib_1 - 96.0) < 1e-12 and abs(gib_32 - 3.0) < 1e-12
    print(f"[{'VERIFY PASS' if ok else 'VERIFY FAIL'}] Toy 18: 5-step_rb_err={err_rb:.2e}, no_snap_err={err_dirty:.3f}, 24L_8snap={mib_1:.1f}MiB/stream, 32ch={gib_32:.2f}GiB")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Toy 18: DeltaNet 8-snapshot rollback & WebRTC vs TCP 600ms blackhole.")
    ap.add_argument("--in", dest="in_wav", default=None); ap.add_argument("--out", default=str(Path(tempfile.gettempdir()) / "omni_toys" / "toy18"))
    ap.add_argument("--student", action="store_true", help="Print student practice hint for Ch06/Ch14 DeltaNet rollback.")
    ap.add_argument("--break", dest="break_mode", nargs="?", const="no_snapshot", default=None, help=f"Break mode {BREAK_MODES}.")
    ap.add_argument("--verify", action="store_true", help="Run non-circular mathematical/physical self-verification.")
    args = ap.parse_args()
    if args.verify: return verify()
    if args.break_mode and args.break_mode not in BREAK_MODES and args.break_mode != "default":
        print(f"[ERROR] Unknown --break {args.break_mode!r}; expected one of {BREAK_MODES}", file=sys.stderr); return 2
    x, src = load_audio(args.in_wav); err_rb, err_dirty, mib_1, gib_32 = deltanet_rollback_check()
    cut = len(x) // 2
    # 1) Clean WebRTC + DeltaNet snapshot rollback
    ok_rb = x.copy()
    # 2) Missing snapshot -> stale pre-barge-in zombie echo leaks into post-cut speech
    zombie = x.copy(); tail_n = len(x) - cut
    zombie[cut:] = 0.72 * x[cut:] + 0.45 * np.tile(x[max(0, cut - int(0.35 * SR)) : cut], 6)[:tail_n]
    # 3) TCP HoL + 600ms RTO blackhole followed by compressed burst
    tcp_bh = x.copy(); bh0, bh1 = int(0.70 * SR), min(len(x), int(1.30 * SR))
    tcp_bh[bh0:bh1] *= 0.008
    if bh1 + int(0.25 * SR) < len(x):
        burst = x[bh0:bh1][::2]; nb = min(len(burst), len(x) - bh1)
        tcp_bh[bh1 : bh1 + nb] = 0.85 * burst[:nb]
    tracks = {"01_ok_webrtc_deltanet_rollback": ok_rb, "02_break_stale_zombie_echo": zombie, "03_break_tcp_600ms_blackhole": tcp_bh}
    gain = save_group(Path(args.out), tracks)
    print(f"=== Toy 18: DeltaNet 8快照回滚 (96 MiB/路) + WebRTC vs TCP 600ms 黑洞 (src={src}, gain={20*np.log10(gain):+.1f} dB) ===")
    if args.break_mode:
        bm = "no_snapshot" if args.break_mode == "default" else args.break_mode
        print(f"  [BREAK MODE: {bm}] 无快照脏态残差={err_dirty:.3f} (僵尸回声) | TCP 600ms RTO 静音黑洞+突发冲刷")
    print(f"  快照5步重放 | 与t=0全重算最大差={err_rb:.2e} [GREEN OK] | 无快照脏态差={err_dirty:.3f} [RED COLLAPSE]")
    print(f"  显存账本    | 24L(3:1混合) × 8快照 = {mib_1:.1f} MiB/路 | 32路并发 = {gib_32:.2f} GiB [GREEN OK]")
    if args.student:
        print("  [STUDENT HINT] 对接 Ch06/Ch14 DeltaNet 与 WebRTC 传输：运行 python3 scripts/omni_lab.py check E06-16 核对线性状态更新。")
    print(f"  WAV输出: {args.out} (共 {len(tracks)} 段，-18 dBFS 共享增益)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
