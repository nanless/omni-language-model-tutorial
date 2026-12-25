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
    """Synthesize /pa-ba-ma-pa-ba/ bilabial plosive + vowel formant syllables with exact onset delay."""
    t_all = np.arange(n_samples, dtype=np.float64) / sample_rate
    f0 = 135.0 + 16.0 * np.sin(2.0 * np.pi * 1.1 * t_all) + 5.0 * np.cos(2.0 * np.pi * 2.3 * t_all)
    phase = 2.0 * np.pi * np.cumsum(f0) / sample_rate

    vowels = [
        [(730.0, 90.0), (1090.0, 110.0), (2440.0, 170.0)],  # /a/
        [(570.0, 85.0), (840.0, 105.0), (2410.0, 175.0)],   # /o/
        [(530.0, 80.0), (1840.0, 115.0), (2480.0, 180.0)],  # /e/
        [(730.0, 90.0), (1090.0, 110.0), (2440.0, 170.0)],  # /a/
        [(300.0, 75.0), (870.0, 100.0), (2240.0, 160.0)],   # /u/
    ]
    sig = np.zeros(n_samples, dtype=np.float64)
    delay_s = delay_ms / 1000.0
    max_harm = 22

    for idx, t0 in enumerate(onset_times_s):
        start_s = t0 + delay_s
        s0 = int(round(start_s * sample_rate))
        seg_len = int(round(0.24 * sample_rate))
        s1 = min(n_samples, s0 + seg_len)
        if s1 <= s0 or s0 < 0:
            continue
        actual_len = s1 - s0
        formants = vowels[idx % len(vowels)]

        # Sharp bilabial plosive release burst (first 18 ms) + resonant vowel body
        burst_n = min(int(0.018 * sample_rate), actual_len)
        white = rng.standard_normal(burst_n)
        burst_env = np.exp(-np.arange(burst_n, dtype=np.float64) / (0.004 * sample_rate))
        burst = 0.28 * np.diff(white, prepend=white[0]) * burst_env

        u = np.linspace(0.0, 1.0, actual_len, dtype=np.float64)
        vowel_env = np.clip(u / 0.08, 0.0, 1.0) * (np.sin(np.pi * u) ** 0.7)
        f0_seg = f0[s0:s1]
        ph_seg = phase[s0:s1]
        v_sig = np.zeros(actual_len, dtype=np.float64)
        for h in range(1, max_harm + 1):
            fh = h * f0_seg
            spec_env = np.zeros(actual_len, dtype=np.float64)
            for fc, bw in formants:
                spec_env += 1.0 / (1.0 + ((fh - fc) / bw) ** 2)
            v_sig += (spec_env / (h ** 0.80)) * np.sin(h * ph_seg)
        v_sig = v_sig / (float(np.max(np.abs(v_sig))) + 1e-12) * 0.72

        seg_total = v_sig * vowel_env
        seg_total[:burst_n] += burst
        sig[s0:s1] += seg_total

    return sig


def _synthesize_robot_contact_slip_impact(n_samples: int, sample_rate: int, rng: np.random.Generator) -> np.ndarray:
    """Contact microphone stream: low-frequency servo hum + snap-fit click (0.80 s) + slip (1.55-2.00 s)."""
    t = np.arange(n_samples, dtype=np.float64) / sample_rate
    # Low-frequency geared actuator hum (< 350 Hz) + gentle contact floor
    hum = (
        0.36 * np.sin(2.0 * np.pi * 85.0 * t)
        + 0.21 * np.sin(2.0 * np.pi * 170.0 * t + 0.5)
        + 0.13 * np.sin(2.0 * np.pi * 255.0 * t + 1.1)
        + 0.007 * rng.standard_normal(n_samples)
    )
    sig = hum.copy()

    # Snap-fit mechanical click impact at 0.80 s (high-Q damped high-frequency resonance)
    c0 = int(round(0.80 * sample_rate))
    c_len = int(round(0.025 * sample_rate))
    tc = np.arange(c_len, dtype=np.float64) / sample_rate
    click = (
        0.32 * np.exp(-tc / 0.0024) * np.sin(2.0 * np.pi * 4200.0 * tc)
        + 0.22 * np.exp(-tc / 0.0017) * np.sin(2.0 * np.pi * 5900.0 * tc)
    )
    sig[c0 : c0 + c_len] += click

    # Sustained frictional object-slip scrape over [1.55, 2.00] s (2.5-6.8 kHz textured noise)
    s0 = int(round(1.55 * sample_rate))
    s_len = int(round(0.45 * sample_rate))
    raw_slip = rng.standard_normal(s_len)
    sp = np.fft.rfft(raw_slip)
    freqs = np.fft.rfftfreq(s_len, d=1.0 / sample_rate)
    sp[(freqs < 2500.0) | (freqs > 6800.0)] = 0.0
    slip = np.fft.irfft(sp, n=s_len)
    u = np.linspace(0.0, 1.0, s_len, dtype=np.float64)
    mod = (0.75 + 0.25 * np.sin(2.0 * np.pi * 19.0 * u)) * (np.sin(np.pi * u) ** 0.45)
    slip = 0.085 * (slip / (float(np.std(slip)) + 1e-12)) * mod
    sig[s0 : s0 + s_len] += slip
    return sig


def _synthesize_voiceguard_estop(
    n_samples: int,
    sample_rate: int,
    rng: np.random.Generator,
    target_active_snr_db: float = 3.0,
) -> tuple[np.ndarray, float]:
    """Urgent spoken 'STOP!' emergency command (1.20-1.56 s) over workshop motor/fan noise."""
    t = np.arange(n_samples, dtype=np.float64) / sample_rate
    # Ambient workshop noise: low-frequency fan/motor hum + pink-shaped mechanical clatter
    raw_n = rng.standard_normal(n_samples)
    sp_n = np.fft.rfft(raw_n)
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / sample_rate)
    shape = 1.0 / np.sqrt(1.0 + (freqs / 650.0) ** 2)
    shape[0] = 0.0
    bg = np.fft.irfft(sp_n * shape, n=n_samples)
    bg = bg / (float(np.std(bg)) + 1e-12)
    workshop = (
        0.14 * bg
        + 0.10 * np.sin(2.0 * np.pi * 110.0 * t)
        + 0.06 * np.sin(2.0 * np.pi * 220.0 * t + 0.8)
    )

    # Spoken "STOP!" command over [1.20, 1.56] s:
    # /s/ sibilant onset (60 ms, 4.2-7.0 kHz) + /t/ plosive burst (15 ms) + urgent /o/ vowel (240 ms) + /p/ stop
    s0 = int(round(1.20 * sample_rate))
    s_len = int(round(0.36 * sample_rate))
    cmd = np.zeros(n_samples, dtype=np.float64)

    # /s/ sibilant
    n_sib = int(round(0.075 * sample_rate))
    raw_s = rng.standard_normal(n_sib)
    sp_s = np.fft.rfft(raw_s)
    f_s = np.fft.rfftfreq(n_sib, d=1.0 / sample_rate)
    sp_s[(f_s < 4000.0) | (f_s > 7200.0)] = 0.0
    sib = np.fft.irfft(sp_s, n=n_sib)
    sib = 0.42 * sib / (float(np.std(sib)) + 1e-12) * np.hanning(n_sib)

    # /o/ urgent high-pitch stressed vowel (f0 rises 215 -> 255 Hz -> falls)
    v_start = s0 + int(round(0.085 * sample_rate))
    v_len = int(round(0.245 * sample_rate))
    tv = np.arange(v_len, dtype=np.float64) / sample_rate
    f0_v = 220.0 + 35.0 * np.sin(np.pi * tv / (v_len / sample_rate))
    ph_v = 2.0 * np.pi * np.cumsum(f0_v) / sample_rate
    formants_o = [(620.0, 95.0), (1020.0, 120.0), (2550.0, 180.0)]
    vowel = np.zeros(v_len, dtype=np.float64)
    for h in range(1, 20):
        fh = h * f0_v
        env = sum(1.0 / (1.0 + ((fh - fc) / bw) ** 2) for fc, bw in formants_o)
        vowel += (env / (h ** 0.72)) * np.sin(h * ph_v)
    vowel = vowel / (float(np.max(np.abs(vowel))) + 1e-12) * (np.sin(np.pi * np.linspace(0.0, 1.0, v_len)) ** 0.65)

    cmd[s0 : s0 + n_sib] += sib
    cmd[v_start : v_start + v_len] += vowel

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
            "16 kHz bilabial-vowel lip-sync speech anchor locked at 0 ms to visual-mouth-opening click beats",
        ),
        "ch18_avatar_desync_lag120ms.wav": (
            "avatar_lipsync_pair",
            gain_a,
            "Identical visual click beats with +120 ms lagging speech (Delta_sync = -120 ms, outside [-60,+40] ms tight window)",
        ),
        "ch18_robot_contact_slip_impact.wav": (
            "embodied_audiovla_pair",
            gain_b,
            "Robot gripper contact mic: low-frequency servo hum + 0.80 s snap-fit click impact + 1.55-2.00 s frictional slip",
        ),
        "ch18_voiceguard_estop_workshop.wav": (
            "embodied_audiovla_pair",
            gain_b,
            "VoiceGuard urgent spoken STOP emergency command (1.20-1.56 s) at +3.0 dB active SNR over workshop noise",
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


def format_listening_guide(lang: str = "zh") -> str:
    """Return concise 3-sentence blind-listening guides for both Chapter 19 (package ch18) audio groups."""
    if lang not in ("zh", "en"):
        raise ValueError(f"Unsupported lang: {lang!r}; expected 'zh' or 'en'")
    if lang == "zh":
        return "\n".join(
            [
                "=== 第 19 章盲听指南（组内共享导出增益，16 kHz 单声道）===",
                "",
                "[组 A：数字人唇形同步锚点（0 ms）vs. 120 ms 音频滞后（§19.2.1）]",
                "  Delta_AV (ms) = 视觉点击时刻 - 声音起振时刻（式 8-12 与 19-4），音频滞后 120 ms 对应 -120 ms。",
                "  文件：ch18_avatar_lipsync_anchor.wav -> ch18_avatar_desync_lag120ms.wav",
                "  1. 先播放 ch18_avatar_lipsync_anchor.wav 再播放 ch18_avatar_desync_lag120ms.wav，跟踪 0.32、0.80、1.28、1.76 与 2.24 s 五个 2.6 kHz 视觉张口提示音。",
                "  2. 锚点片段中每个提示音与双唇爆破音 /p, b/ 起振紧密对齐（Delta_sync = 0 ms），而滞后片段中语音拖后 120 ms（Delta_sync = -120 ms），产生明显的双击错位感。",
                "  3. 尽管 -120 ms 勉强位于一般广播可察觉门限（-125 ms）内，但已超出近景数字人 [-60, +40] ms 紧窗口达 60 ms，说明必须将音频与视频 PTS 重新复用对齐。",
                "",
                "[组 B：具身 Audio-VLA 接触声学与 VoiceGuard 车间急停（§19.5.2-19.5.3）]",
                "  文件：ch18_robot_contact_slip_impact.wav -> ch18_voiceguard_estop_workshop.wav",
                "  1. 播放 ch18_robot_contact_slip_impact.wav，透过平稳的 85/170/255 Hz 伺服电机嗡鸣辨听 0.80 s 处的清脆卡扣撞击声与 1.55-2.00 s 的摩擦滑动声，随后播放 ch18_voiceguard_estop_workshop.wav 并重点关注 1.20-1.56 s。",
                "  2. 对比瞬态高峭度金属撞击（kurtosis ~ 11.2）与持续砂纸状滑移（kurtosis ~ 4.3），并听取急促口令 'STOP!' 在 +3.0 dB 有效信噪比下穿透车间风扇噪声。",
                "  3. 高通探针可衰减约 38 dB 电机嗡鸣；上述合成输入片段不用于度量真实检测延迟或停机耗时。",
            ]
        )
    return "\n".join(
        [
            "=== Chapter 19 Blind-Listening Guide (Shared Per-Group Gain, 16 kHz) ===",
            "",
            "[Group A: Talking-Avatar Lip-Sync Anchor (0 ms) vs. 120 ms Audio Lag (§19.2.1)]",
            "  Delta_AV (ms) = visual click time - sound onset time (Eqs. 8-12 and 18-4). A 120 ms audio lag gives -120 ms.",
            "  Files: ch18_avatar_lipsync_anchor.wav -> ch18_avatar_desync_lag120ms.wav",
            "  1. Play ch18_avatar_lipsync_anchor.wav then ch18_avatar_desync_lag120ms.wav, tracking the five 2.6 kHz visual mouth-opening click beats at 0.32, 0.80, 1.28, 1.76, and 2.24 s.",
            "  2. In the anchor clip each click locks tightly onto the bilabial /p, b/ plosive onset (Delta_sync = 0 ms), whereas the desync clip creates an unmistakable double-hit feel as speech trails 120 ms behind (Delta_sync = -120 ms).",
            "  3. Even though -120 ms barely sits inside general broadcast detectability (-125 ms), it breaches the [-60, +40] ms close-up avatar window by 60 ms, demonstrating why Avatar Workers must re-mux audio to shared video PTS.",
            "",
            "[Group B: Embodied Audio-VLA Contact Acoustics & VoiceGuard Workshop E-Stop (§19.5.2-19.5.3)]",
            "  Files: ch18_robot_contact_slip_impact.wav -> ch18_voiceguard_estop_workshop.wav",
            "  1. Play ch18_robot_contact_slip_impact.wav listening through the steady 85/170/255 Hz servo hum for the crisp high-frequency snap-fit click at 0.80 s and the textured frictional slip across 1.55-2.00 s, then play ch18_voiceguard_estop_workshop.wav focusing on 1.20-1.56 s.",
            "  2. Contrast the momentary high-kurtosis metallic click (kurtosis ~ 11.2) against the sustained sandy scrape (kurtosis ~ 4.3), and notice how the urgent spoken 'STOP!' cuts through heavy workshop fan noise at +3.0 dB active SNR.",
            "  3. The high-pass probe attenuates motor hum by about 38 dB. These synthetic input clips do not measure detection or stop latency.",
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
        print(format_listening_guide(args.lang))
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
