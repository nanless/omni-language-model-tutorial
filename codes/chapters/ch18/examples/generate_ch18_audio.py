"""Generate deterministic Chapter 18 audio demonstrations + MANIFEST.json (zero GPU).

Usage (from repository root):
    .venv/bin/python -m codes.chapters.ch18.examples.generate_ch18_audio
    .venv/bin/python -m codes.chapters.ch18.examples.generate_ch18_audio --check
    .venv/bin/python -m codes.chapters.ch18.examples.generate_ch18_audio --guide
"""
from __future__ import annotations

import argparse
import hashlib
import io
import math
import os
from pathlib import Path
import sys
import tempfile
import wave

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[4]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from codes.chapters.audio_inputs import fade_edges, generator_inputs, input_digests

from codes.chapters.ch00.io_contracts import (
    same_metadata,
    strict_json_loads,
    validate_asset_directory,
    write_json_report,
)
from codes.chapters.ch18.core.multiclock_avatar_vla import contact_acoustic_transient_detector

SAMPLE_RATE = 16000
DURATION_S = 2.56
N_SAMPLES = int(round(SAMPLE_RATE * DURATION_S))  # 40960
SEED = 202617

INPUTS = generator_inputs(__file__)
AUDIO_DIR = Path(__file__).resolve().parent.parent / "audio"
MANIFEST_NAME = "MANIFEST.json"
EXPECTED_WAVS = (
    "ch18_avatar_lipsync_anchor.wav",
    "ch18_avatar_desync_lag120ms.wav",
    "ch18_robot_contact_slip_impact.wav",
    "ch18_voiceguard_estop_workshop.wav",
)
EXPECTED_MEMBERS = (*EXPECTED_WAVS, MANIFEST_NAME)

SYNC_BEAT_TIMES_S = (0.32, 0.80, 1.28, 1.76, 2.24)
DESYNC_LAG_MS = 120.0


REAL_AUDIO_DIR = Path(__file__).resolve().parents[4] / "assets" / "audio" / "real_voice" / "downloaded"


def _load_real_wav(
    filename: str,
    n_samples: int,
    *,
    start_s: float = 0.0,
    peak_target: float | None = 0.78,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Load a deterministic 16 kHz mono PCM16 slice from assets/audio/real_voice/downloaded/."""
    wav_path = REAL_AUDIO_DIR / filename
    with wave.open(str(wav_path), "rb") as wf:
        if wf.getframerate() != sample_rate or wf.getnchannels() != 1 or wf.getsampwidth() != 2:
            raise ValueError(f"Expected 16 kHz mono PCM16 real source: {wav_path}")
        raw = wf.readframes(wf.getnframes())
    data = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    s0 = max(0, int(round(start_s * sample_rate)))
    seg = data[s0 : s0 + n_samples].copy()
    if seg.size < n_samples:
        seg = np.pad(seg, (0, n_samples - seg.size))
    seg -= float(np.mean(seg))
    if peak_target is not None:
        peak = float(np.max(np.abs(seg))) + 1e-12
        seg = peak_target * (seg / peak)
    return seg


def _synthesize_visual_click_track(
    n_samples: int,
    sample_rate: int,
    beat_times_s: tuple[float, ...],
) -> np.ndarray:
    """Short, crisp 2.6 kHz visual-mouth-opening cue click markers at exact timestamps."""
    track = np.zeros(n_samples, dtype=np.float64)
    click_len = int(round(0.012 * sample_rate))
    tc = np.arange(click_len, dtype=np.float64) / sample_rate
    pulse = 0.58 * np.exp(-tc / 0.0018) * np.sin(2.0 * np.pi * 2600.0 * tc)
    for t_beat in beat_times_s:
        idx = int(round(t_beat * sample_rate))
        end = min(n_samples, idx + click_len)
        if end > idx >= 0:
            track[idx:end] += pulse[: end - idx]
    return track


def _synthesize_bilabial_syllables(
    n_samples: int,
    sample_rate: int,
    onset_times_s: tuple[float, ...],
    delay_ms: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Place five real Mandarin speech syllables (zh_male_clean.wav) at exact onset times + delay."""
    _ = rng
    src_offsets_s = (0.28, 0.72, 1.30, 1.92, 2.55)
    seg_len = int(round(0.24 * sample_rate))
    sig = np.zeros(n_samples, dtype=np.float64)
    delay_s = delay_ms / 1000.0

    for idx, t0 in enumerate(onset_times_s):
        start_s = t0 + delay_s
        s0 = int(round(start_s * sample_rate))
        s1 = min(n_samples, s0 + seg_len)
        if s1 <= s0 or s0 < 0:
            continue
        actual_len = s1 - s0
        real_syl = _load_real_wav(
            "zh_male_clean.wav", actual_len, start_s=src_offsets_s[idx % len(src_offsets_s)], peak_target=0.72
        )
        u = np.linspace(0.0, 1.0, actual_len, dtype=np.float64)
        # Sharp 8 ms speech onset lock + smooth 25 ms syllable release
        env = np.clip(u / 0.035, 0.0, 1.0) * np.clip((1.0 - u) / 0.12, 0.0, 1.0)
        sig[s0:s1] += real_syl * env

    return fade_edges(sig, sample_rate)


def _synthesize_robot_contact_slip_impact(n_samples: int, sample_rate: int, rng: np.random.Generator) -> np.ndarray:
    """Contact microphone stream from real industrial recordings: low-passed healthy machine hum +
    fault-bearing snap-fit click impact (0.80 s) + high-frequency frictional slip (1.55-2.00 s).
    """
    _ = rng
    # Authentic industrial actuator hum: low-pass real healthy machine vibration (< 500 Hz)
    healthy = _load_real_wav("ind_machine_healthy_real.wav", n_samples, start_s=0.0, peak_target=0.55)
    sp_h = np.fft.rfft(healthy)
    freqs_all = np.fft.rfftfreq(n_samples, d=1.0 / sample_rate)
    lpf = 1.0 / (1.0 + (freqs_all / 420.0) ** 8)
    lpf[freqs_all >= 1600.0] = 0.0
    hum = np.fft.irfft(sp_h * lpf, n=n_samples)
    hum = 0.42 * hum / (float(np.max(np.abs(hum))) + 1e-12)
    sig = hum.copy()

    # Load real CWRU outer-race fault bearing high-frequency mechanical texture
    fault = _load_real_wav("ind_machine_fault_real.wav", n_samples, start_s=0.0, peak_target=0.80)

    # Event 1: Snap-fit mechanical click impact at 0.80 s (high-Q damped HF impact burst)
    c0 = int(round(0.80 * sample_rate))
    c_len = int(round(0.025 * sample_rate))
    tc = np.arange(c_len, dtype=np.float64) / sample_rate
    fault_click = fault[c0 : c0 + c_len].copy()
    sp_c = np.fft.rfft(fault_click)
    f_c = np.fft.rfftfreq(c_len, d=1.0 / sample_rate)
    sp_c[f_c < 2500.0] = 0.0
    hf_click = np.fft.irfft(sp_c, n=c_len)
    hf_click = hf_click / (float(np.max(np.abs(hf_click))) + 1e-12)
    click = (
        0.34 * np.exp(-tc / 0.0022) * hf_click
        + 0.24 * np.exp(-tc / 0.0020) * np.sin(2.0 * np.pi * 4300.0 * tc)
    )
    sig[c0 : c0 + c_len] += click

    # Event 2: Sustained frictional object-slip scrape over [1.55, 2.00] s (2.5-6.8 kHz real fault texture)
    s0 = int(round(1.55 * sample_rate))
    s_len = int(round(0.45 * sample_rate))
    fault_slip = fault[s0 : s0 + s_len].copy()
    sp_s = np.fft.rfft(fault_slip)
    f_s = np.fft.rfftfreq(s_len, d=1.0 / sample_rate)
    sp_s[(f_s < 2500.0) | (f_s > 6800.0)] = 0.0
    slip = np.fft.irfft(sp_s, n=s_len)
    u = np.linspace(0.0, 1.0, s_len, dtype=np.float64)
    mod = (0.78 + 0.22 * np.sin(2.0 * np.pi * 19.0 * u)) * (np.sin(np.pi * u) ** 0.45)
    slip = 0.095 * (slip / (float(np.std(slip)) + 1e-12)) * mod
    sig[s0 : s0 + s_len] += slip
    return sig


def _synthesize_voiceguard_estop(
    n_samples: int,
    sample_rate: int,
    rng: np.random.Generator,
    target_active_snr_db: float = 3.0,
) -> tuple[np.ndarray, float]:
    """Urgent real Mandarin speech command (zh_male_clean.wav, 1.20-1.56 s) over real industrial
    workshop machine noise (ind_machine_healthy_real.wav) calibrated to exact +3.0 dB active SNR.
    """
    _ = rng
    # Real industrial workshop mechanical floor
    workshop = _load_real_wav("ind_machine_healthy_real.wav", n_samples, start_s=0.50, peak_target=0.35)

    # Real urgent Mandarin speech burst placed over [1.20, 1.56] s
    s0 = int(round(1.20 * sample_rate))
    s_len = int(round(0.36 * sample_rate))
    cmd = np.zeros(n_samples, dtype=np.float64)
    cmd_seg = _load_real_wav("zh_male_clean.wav", s_len, start_s=0.68, peak_target=0.80)
    u = np.linspace(0.0, 1.0, s_len, dtype=np.float64)
    cmd_env = np.clip(u / 0.05, 0.0, 1.0) * np.clip((1.0 - u) / 0.08, 0.0, 1.0)
    cmd[s0 : s0 + s_len] = cmd_seg * cmd_env

    # Calibrate active command segment [1.20, 1.56] s to exact target_active_snr_db over workshop noise
    active_cmd = cmd[s0 : s0 + s_len]
    active_bg = workshop[s0 : s0 + s_len]
    p_bg = float(np.mean(active_bg ** 2)) + 1e-12
    p_cmd_raw = float(np.mean(active_cmd ** 2)) + 1e-12
    target_p_cmd = p_bg * (10.0 ** (target_active_snr_db / 10.0))
    cmd_scaled = cmd * math.sqrt(target_p_cmd / p_cmd_raw)
    measured_snr_db = 10.0 * math.log10(
        (float(np.mean(cmd_scaled[s0 : s0 + s_len] ** 2)) + 1e-12) / p_bg
    )
    return workshop + cmd_scaled, measured_snr_db


def _encode_pcm16_wav_bytes(signal: np.ndarray, sample_rate: int = SAMPLE_RATE) -> bytes:
    clipped = np.clip(signal, -1.0, 1.0)
    pcm = np.round(clipped * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def _signal_stats(sig: np.ndarray) -> tuple[float, float]:
    rms = float(np.sqrt(np.mean(sig ** 2))) + 1e-12
    peak = float(np.max(np.abs(sig))) + 1e-12
    return round(20.0 * math.log10(rms), 3), round(20.0 * math.log10(peak), 3)


def synthesize_all_ch18_assets() -> tuple[dict[str, bytes], dict]:
    """Synthesize all 4 deterministic Chapter 18 WAVs + MANIFEST dict in memory."""
    rng = np.random.default_rng(SEED)

    # Group A: Lip-sync anchor (0 ms) vs. +120 ms lagging desync with identical click markers
    clicks = _synthesize_visual_click_track(N_SAMPLES, SAMPLE_RATE, SYNC_BEAT_TIMES_S)
    speech_0ms = _synthesize_bilabial_syllables(
        N_SAMPLES, SAMPLE_RATE, SYNC_BEAT_TIMES_S, delay_ms=0.0, rng=np.random.default_rng(SEED + 1)
    )
    speech_lag120 = _synthesize_bilabial_syllables(
        N_SAMPLES, SAMPLE_RATE, SYNC_BEAT_TIMES_S, delay_ms=DESYNC_LAG_MS, rng=np.random.default_rng(SEED + 1)
    )
    anchor_raw = clicks + speech_0ms
    desync_raw = clicks + speech_lag120

    group_a_raw = {
        "ch18_avatar_lipsync_anchor.wav": anchor_raw,
        "ch18_avatar_desync_lag120ms.wav": desync_raw,
    }
    gain_a = round(0.85 / max(max(float(np.max(np.abs(s))) for s in group_a_raw.values()), 1e-12), 6)
    group_a = {k: v * gain_a for k, v in group_a_raw.items()}

    # Group B: Embodied Audio-VLA contact slip/impact + VoiceGuard spoken E-stop over workshop noise
    contact_raw = _synthesize_robot_contact_slip_impact(N_SAMPLES, SAMPLE_RATE, rng)
    estop_raw, estop_snr_db = _synthesize_voiceguard_estop(N_SAMPLES, SAMPLE_RATE, rng, target_active_snr_db=3.0)

    group_b_raw = {
        "ch18_robot_contact_slip_impact.wav": fade_edges(contact_raw, SAMPLE_RATE),
        "ch18_voiceguard_estop_workshop.wav": fade_edges(estop_raw, SAMPLE_RATE),
    }
    gain_b = round(0.85 / max(max(float(np.max(np.abs(s))) for s in group_b_raw.values()), 1e-12), 6)
    group_b = {k: v * gain_b for k, v in group_b_raw.items()}

    # Diagnostics on exported contact audio
    det_contact = contact_acoustic_transient_detector(
        group_b["ch18_robot_contact_slip_impact.wav"], sample_rate=SAMPLE_RATE, hf_cutoff_hz=2000.0, z_thresh=5.5
    )

    all_signals = {**group_a, **group_b}
    meta_desc = {
        "ch18_avatar_lipsync_anchor.wav": (
            "avatar_lipsync_pair",
            gain_a,
            "16 kHz real Mandarin speech (zh_male_clean.wav) lip-sync anchor locked at 0 ms to visual-mouth-opening click beats",
        ),
        "ch18_avatar_desync_lag120ms.wav": (
            "avatar_lipsync_pair",
            gain_a,
            "Identical visual click beats with +120 ms lagging real Mandarin speech (Delta_sync = -120 ms, outside [-60,+40] ms tight window)",
        ),
        "ch18_robot_contact_slip_impact.wav": (
            "embodied_audiovla_pair",
            gain_b,
            "Robot gripper contact mic (real industrial machine/fault recordings): low-pass servo hum + 0.80 s snap-fit click impact + 1.55-2.00 s frictional slip",
        ),
        "ch18_voiceguard_estop_workshop.wav": (
            "embodied_audiovla_pair",
            gain_b,
            "VoiceGuard urgent real Mandarin speech command (zh_male_clean.wav, 1.20-1.56 s) at +3.0 dB active SNR over real industrial workshop noise",
        ),
    }

    wav_bytes_map: dict[str, bytes] = {}
    files_meta: list[dict] = []
    for fname in EXPECTED_WAVS:
        sig = all_signals[fname]
        raw_bytes = _encode_pcm16_wav_bytes(sig, SAMPLE_RATE)
        wav_bytes_map[fname] = raw_bytes
        sha = hashlib.sha256(raw_bytes).hexdigest()
        rms_db, peak_db = _signal_stats(sig)
        group_name, gain_val, desc = meta_desc[fname]
        entry: dict = {
            "filename": fname,
            "group": group_name,
            "sample_rate": SAMPLE_RATE,
            "channels": 1,
            "sample_width_bytes": 2,
            "n_samples": int(sig.size),
            "duration_s": round(sig.size / SAMPLE_RATE, 4),
            "export_gain": gain_val,
            "rms_dbfs": rms_db,
            "peak_dbfs": peak_db,
            "bytes": len(raw_bytes),
            "sha256": sha,
            "description": desc,
        }
        if fname == "ch18_avatar_lipsync_anchor.wav":
            entry["visual_click_times_s"] = list(SYNC_BEAT_TIMES_S)
            entry["sync_lead_ms"] = 0.0
        elif fname == "ch18_avatar_desync_lag120ms.wav":
            entry["visual_click_times_s"] = list(SYNC_BEAT_TIMES_S)
            entry["sync_lead_ms"] = -DESYNC_LAG_MS
            entry["audio_lag_ms"] = DESYNC_LAG_MS
        elif fname == "ch18_robot_contact_slip_impact.wav":
            entry["detected_events"] = [
                {
                    "event_type": e["event_type"],
                    "start_s": round(e["start_s"], 3),
                    "duration_ms": round(e["duration_ms"], 1),
                    "hf_kurtosis": round(e["hf_kurtosis"], 2),
                }
                for e in det_contact["events"]
            ]
            entry["hum_rejection_db"] = round(det_contact["hum_rejection_db"], 2)
        elif fname == "ch18_voiceguard_estop_workshop.wav":
            entry["command_window_s"] = [1.2, 1.56]
            entry["target_active_snr_db"] = 3.0
            entry["measured_active_snr_db"] = round(estop_snr_db, 4)
        files_meta.append(entry)

    manifest = {
        "generator_inputs": input_digests(INPUTS),
        "schema_version": "1.0",
        "chapter": "ch18",
        "generator": "codes/chapters/ch18/examples/generate_ch18_audio.py",
        "seed": SEED,
        "sample_rate": SAMPLE_RATE,
        "shared_group_gains": {
            "avatar_lipsync_pair": gain_a,
            "embodied_audiovla_pair": gain_b,
        },
        "files": files_meta,
    }
    return wav_bytes_map, manifest


# Backward-compatible alias for any external caller
synthesize_all_ch17_assets = synthesize_all_ch18_assets


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".wav-", dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)


def generate_audio(output_dir: Path = AUDIO_DIR) -> dict:
    validate_asset_directory(output_dir, EXPECTED_MEMBERS, check=False)
    output_dir.mkdir(parents=True, exist_ok=True)
    wav_bytes_map, manifest = synthesize_all_ch18_assets()
    for fname, raw_bytes in wav_bytes_map.items():
        _atomic_write_bytes(output_dir / fname, raw_bytes)
    write_json_report(output_dir / MANIFEST_NAME, manifest)
    return manifest


def check_audio(output_dir: Path = AUDIO_DIR) -> None:
    validate_asset_directory(output_dir, EXPECTED_MEMBERS, check=True)
    wav_bytes_map, expected_manifest = synthesize_all_ch18_assets()
    actual_manifest = strict_json_loads((output_dir / MANIFEST_NAME).read_bytes())
    if not same_metadata(actual_manifest, expected_manifest):
        raise ValueError("MANIFEST.json metadata differs from deterministic generator output")
    for fname, expected_bytes in wav_bytes_map.items():
        disk_bytes = (output_dir / fname).read_bytes()
        if hashlib.sha256(disk_bytes).hexdigest() != hashlib.sha256(expected_bytes).hexdigest():
            raise ValueError(f"WAV byte digest mismatch for {fname}")


def _load_or_synthesize_manifest(output_dir: Path = AUDIO_DIR) -> dict:
    manifest_path = output_dir / MANIFEST_NAME
    if manifest_path.exists():
        return strict_json_loads(manifest_path.read_bytes())
    _, manifest = synthesize_all_ch18_assets()
    return manifest


def format_listening_guide(lang: str = "zh", output_dir: Path = AUDIO_DIR) -> str:
    """Return concise 3-sentence blind-listening guides for both Chapter 19 (package ch18) audio groups."""
    if lang not in ("zh", "en"):
        raise ValueError(f"Unsupported lang: {lang!r}; expected 'zh' or 'en'")
    manifest = _load_or_synthesize_manifest(output_dir)
    by_name = {item["filename"]: item for item in manifest["files"]}
    gains = manifest["shared_group_gains"]
    f_contact = by_name["ch18_robot_contact_slip_impact.wav"]
    f_estop = by_name["ch18_voiceguard_estop_workshop.wav"]
    ev_by_type = {ev["event_type"]: ev for ev in f_contact["detected_events"]}
    ev_impact = ev_by_type["impact_click"]
    ev_slip = ev_by_type["frictional_slip"]
    hum_rej = f_contact["hum_rejection_db"]
    cmd_start, cmd_end = f_estop["command_window_s"]
    estop_snr = f_estop["measured_active_snr_db"]
    if lang == "zh":
        return "\n".join(
            [
                "=== 第 19 章盲听指南（组内共享导出增益，16 kHz 单声道，真实工业轴承与普通话男声母源）===",
                "",
                f"[组 A：数字人唇形同步锚点（0 ms）vs. 120 ms 音频滞后（§19.2.1，共享增益 = {gains['avatar_lipsync_pair']:.4f}）]",
                "  Delta_AV (ms) = 视觉点击时刻 - 声音起振时刻（式 8-12 与 19-4），音频滞后 120 ms 对应 -120 ms。",
                "  文件：ch18_avatar_lipsync_anchor.wav -> ch18_avatar_desync_lag120ms.wav（母源：zh_male_clean.wav）",
                "  1. 先播放 ch18_avatar_lipsync_anchor.wav 再播放 ch18_avatar_desync_lag120ms.wav，跟踪 0.32、0.80、1.28、1.76 与 2.24 s 五个 2.6 kHz 视觉张口提示音。",
                "  2. 锚点片段中每个提示音与真实普通话男声（zh_male_clean.wav）的音节起振紧密对齐（Delta_sync = 0 ms），而滞后片段中语音拖后 120 ms（Delta_sync = -120 ms），产生明显的双击错位感。",
                "  3. 尽管 -120 ms 勉强位于一般广播可察觉门限（-125 ms）内，但已超出近景数字人 [-60, +40] ms 紧窗口达 60 ms，说明必须将音频与视频 PTS 重新复用对齐。",
                "",
                f"[组 B：具身 Audio-VLA 接触声学与 VoiceGuard 车间急停（§19.5.2-19.5.3，共享增益 = {gains['embodied_audiovla_pair']:.4f}）]",
                "  文件：ch18_robot_contact_slip_impact.wav -> ch18_voiceguard_estop_workshop.wav（母源：ind_machine_healthy_real.wav + ind_machine_fault_real.wav + zh_male_clean.wav）",
                f"  1. 播放 ch18_robot_contact_slip_impact.wav，透过真实 CWRU 工业轴承低通伺服嗡鸣（ind_machine_healthy_real.wav，<500 Hz）辨听 0.80 s 处的清脆卡扣撞击声与 1.55-2.00 s 的摩擦滑动声（来自真实故障轴承高频纹理 ind_machine_fault_real.wav），随后播放 ch18_voiceguard_estop_workshop.wav 并重点关注 {cmd_start:.2f}-{cmd_end:.2f} s。",
                f"  2. 对比瞬态高峭度金属撞击（实测 hf_kurtosis = {ev_impact['hf_kurtosis']:.2f}，检出起点 {ev_impact['start_s']:.3f} s，时长 {ev_impact['duration_ms']:.1f} ms）与持续摩擦滑移（实测 hf_kurtosis = {ev_slip['hf_kurtosis']:.2f}，检出起点 {ev_slip['start_s']:.3f} s，时长 {ev_slip['duration_ms']:.1f} ms），并听取急促的真实普通话男声急停指令（zh_male_clean.wav）在 +{estop_snr:.1f} dB 有效信噪比下穿透真实工业车间噪声。",
                f"  3. 2 kHz 高通探针实测抑制低频伺服嗡鸣达 {hum_rej:.2f} dB；上述基于真实母源构造的输入片段仅用于声学机理对照，不用于度量真实部署的检测或停机延迟。",
            ]
        )
    return "\n".join(
        [
            "=== Chapter 19 Blind-Listening Guide (Shared Per-Group Gain, 16 kHz, Real CWRU Bearing & Mandarin Speech Masters) ===",
            "",
            f"[Group A: Talking-Avatar Lip-Sync Anchor (0 ms) vs. 120 ms Audio Lag (§19.2.1, shared gain = {gains['avatar_lipsync_pair']:.4f})]",
            "  Delta_AV (ms) = visual click time - sound onset time (Eqs. 8-12 and 19-4). A 120 ms audio lag gives -120 ms.",
            "  Files: ch18_avatar_lipsync_anchor.wav -> ch18_avatar_desync_lag120ms.wav (source: zh_male_clean.wav)",
            "  1. Play ch18_avatar_lipsync_anchor.wav then ch18_avatar_desync_lag120ms.wav, tracking the five 2.6 kHz visual mouth-opening click beats at 0.32, 0.80, 1.28, 1.76, and 2.24 s.",
            "  2. In the anchor clip each click locks tightly onto the real Mandarin male speech onset (zh_male_clean.wav, Delta_sync = 0 ms), whereas the desync clip creates an unmistakable double-hit feel as speech trails 120 ms behind (Delta_sync = -120 ms).",
            "  3. Even though -120 ms barely sits inside general broadcast detectability (-125 ms), it breaches the [-60, +40] ms close-up avatar window by 60 ms, demonstrating why Avatar Workers must re-mux audio to shared video PTS.",
            "",
            f"[Group B: Embodied Audio-VLA Contact Acoustics & VoiceGuard Workshop E-Stop (§19.5.2-19.5.3, shared gain = {gains['embodied_audiovla_pair']:.4f})]",
            "  Files: ch18_robot_contact_slip_impact.wav -> ch18_voiceguard_estop_workshop.wav (sources: ind_machine_healthy_real.wav + ind_machine_fault_real.wav + zh_male_clean.wav)",
            f"  1. Play ch18_robot_contact_slip_impact.wav listening through the low-passed real CWRU industrial bearing hum (ind_machine_healthy_real.wav, <500 Hz) for the crisp snap-fit click at 0.80 s and the textured frictional slip across 1.55-2.00 s (derived from real fault bearing texture ind_machine_fault_real.wav), then play ch18_voiceguard_estop_workshop.wav focusing on {cmd_start:.2f}-{cmd_end:.2f} s.",
            f"  2. Contrast the momentary high-kurtosis impact click (measured hf_kurtosis = {ev_impact['hf_kurtosis']:.2f}, onset {ev_impact['start_s']:.3f} s, duration {ev_impact['duration_ms']:.1f} ms) against the sustained frictional slip (measured hf_kurtosis = {ev_slip['hf_kurtosis']:.2f}, onset {ev_slip['start_s']:.3f} s, duration {ev_slip['duration_ms']:.1f} ms), and notice how the urgent real Mandarin male E-stop utterance (zh_male_clean.wav) cuts through real industrial workshop noise at +{estop_snr:.1f} dB active SNR.",
            f"  3. The 2 kHz high-pass probe rejects low-frequency actuator hum by {hum_rej:.2f} dB; these real-source test clips illustrate acoustic separation physics and do not measure end-to-end robot detection or stopping latency.",
        ]
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify existing WAVs and MANIFEST.json match exactly")
    parser.add_argument("--guide", action="store_true", help="Print concise 3-sentence blind-listening instructions")
    parser.add_argument("--lang", choices=("zh", "en"), default="zh", help="Language for --guide output (zh or en)")
    parser.add_argument("--output-dir", type=Path, default=AUDIO_DIR)
    args = parser.parse_args(argv)

    if args.guide:
        print(format_listening_guide(args.lang, output_dir=args.output_dir))
        return 0

    if args.check:
        try:
            check_audio(args.output_dir)
        except ValueError as exc:
            print(f"[FAIL] ch18 audio check failed: {exc}", file=sys.stderr)
            return 1
        print(f"[OK] Verified {len(EXPECTED_WAVS)} WAV files and {MANIFEST_NAME} in {args.output_dir}")
        return 0

    manifest = generate_audio(args.output_dir)
    print(f"[OK] Generated {len(manifest['files'])} WAV files + {MANIFEST_NAME} in {args.output_dir}")
    for item in manifest["files"]:
        print(
            f"  {item['filename']:<36} gain={item['export_gain']:.4f} "
            f"rms={item['rms_dbfs']:6.2f} dBFS peak={item['peak_dbfs']:6.2f} dBFS"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
