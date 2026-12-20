"""Deterministic zero-GPU audio asset generator for Chapter 7.

Generates 6 controlled listening WAV files in ``codes/chapters/ch07/audio/`` plus
``MANIFEST.json`` using ONE shared explicit export gain across the entire group
(no per-file peak normalization):
  1. ch07_ser_excited_fast.wav      - High-arousal prosody (high f0/range, fast rate, bright centroid)
  2. ch07_ser_calm_slow.wav         - Low-arousal prosody (low steady f0, slow rate, warm centroid)
  3. ch07_ser_hesitant_pause.wav    - Hesitant prosody (rising inflection, long silence pauses)
  4. ch07_scene_alarm_plus_voice.wav - Polyphonic scene: speech formants + pulsed high-freq alarm
  5. ch07_scene_rain_plus_chime.wav  - Polyphonic scene: filtered rain ambience + resonant chimes
  6. ch07_temporal_order_ab_vs_ba.wav - Temporal-order probe: A->B (0-1.2s) vs. B->A (1.2-2.4s)

Usage (from repository root):
    .venv/bin/python -m codes.chapters.ch07.examples.generate_ch07_audio
    .venv/bin/python -m codes.chapters.ch07.examples.generate_ch07_audio --check
    .venv/bin/python -m codes.chapters.ch07.examples.generate_ch07_audio --guide
"""
from __future__ import annotations

import argparse
import hashlib
import io
import math
from pathlib import Path
import sys
import wave

import numpy as np

from codes.chapters.audio_inputs import generator_inputs, input_digests

from codes.chapters.ch00.io_contracts import (
    same_metadata,
    strict_json_loads,
    validate_asset_directory,
    validate_parent_chain,
    write_json_report,
)

INPUTS = generator_inputs(__file__)
AUDIO_DIR = Path(__file__).resolve().parent.parent / "audio"
SAMPLE_RATE = 16000
DURATION_S = 2.4
N_SAMPLES = int(round(SAMPLE_RATE * DURATION_S))  # 38400 samples = 2.4000 s
SEED = 2026
SHARED_EXPORT_GAIN = 0.55

WAV_SPECS: list[tuple[str, str]] = [
    ("ch07_ser_excited_fast.wav", "高唤醒激动副语言（高基频、宽音域、快语速、高谱质心）"),
    ("ch07_ser_calm_slow.wav", "低唤醒平静副语言（低稳基频、慢语速、柔和低中频谱质心）"),
    ("ch07_ser_hesitant_pause.wav", "犹豫停顿副语言（高频停顿占比、微抖动与句尾微升调）"),
    ("ch07_scene_alarm_plus_voice.wav", "复调声学场景一：人声元音流叠加高频脉冲警报声"),
    ("ch07_scene_rain_plus_chime.wav", "复调声学场景二：宽带雨声背景叠加谐波衰减风铃声"),
    ("ch07_temporal_order_ab_vs_ba.wav", "时序盲诊断对：前半段警报后风铃（A->B）对比后半段风铃后警报（B->A）"),
]


def _fade_edges(sig: np.ndarray, fade_samples: int = 320) -> np.ndarray:
    out = sig.copy()
    f = min(fade_samples, out.size // 4)
    if f > 1:
        ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(f, dtype=np.float64) / f)
        out[:f] *= ramp
        out[-f:] *= ramp[::-1]
    return out


def _synth_formant_voice(
    t: np.ndarray,
    f0: np.ndarray,
    *,
    formant_scale: float = 1.0,
    harmonic_decay: float = 0.72,
    n_harmonics: int = 24,
) -> np.ndarray:
    """Synthesize smooth 4-vowel formant-filtered harmonic voice over arbitrary f0(t)."""
    sample_rate = round(1.0 / (t[1] - t[0]))
    phase = 2.0 * np.pi * np.cumsum(f0) / sample_rate
    vowels = np.array(
        [
            [[720.0, 85.0], [1150.0, 110.0], [2450.0, 170.0]],
            [[310.0, 70.0], [2200.0, 120.0], [2950.0, 185.0]],
            [[520.0, 75.0], [1820.0, 110.0], [2500.0, 175.0]],
            [[680.0, 85.0], [1180.0, 110.0], [2420.0, 165.0]],
        ],
        dtype=np.float64,
    )
    u = np.clip(t / max(float(t[-1]), 1e-6) * (len(vowels) - 1), 0.0, len(vowels) - 1.000001)
    seg = u.astype(int)
    frac = u - seg
    fc_all = ((1.0 - frac[:, None]) * vowels[seg, :, 0] + frac[:, None] * vowels[seg + 1, :, 0]) * formant_scale
    bw_all = (1.0 - frac[:, None]) * vowels[seg, :, 1] + frac[:, None] * vowels[seg + 1, :, 1]
    sig = np.zeros_like(t, dtype=np.float64)
    for h in range(1, n_harmonics + 1):
        freq_h = h * f0[:, None]
        env = np.sum(1.0 / (1.0 + ((freq_h - fc_all) / bw_all) ** 2), axis=1)
        sig += (env / (h ** harmonic_decay)) * np.sin(h * phase)
    sig /= np.max(np.abs(sig)) + 1e-12
    return sig


def _syllable_envelope(t: np.ndarray, centers_s: list[float], widths_s: list[float]) -> np.ndarray:
    """Build smooth raised-Gaussian syllable amplitude envelope."""
    env = np.zeros_like(t, dtype=np.float64)
    for c, w in zip(centers_s, widths_s):
        env += np.exp(-0.5 * ((t - c) / max(w, 1e-4)) ** 2)
    return np.clip(env, 0.0, 1.0)


def _synth_alarm_burst(t_local: np.ndarray) -> np.ndarray:
    """Crisp dual-tone high-frequency alarm burst (2480 Hz + 2960 Hz)."""
    dur = float(t_local[-1] - t_local[0]) if t_local.size > 1 else 0.1
    win = np.sin(np.pi * np.clip(t_local / max(dur, 1e-6), 0.0, 1.0)) ** 0.35
    tone = 0.65 * np.sin(2.0 * np.pi * 2480.0 * t_local) + 0.35 * np.sin(2.0 * np.pi * 2960.0 * t_local)
    return win * tone


def _synth_chime_strike(t_local: np.ndarray, base_hz: float = 523.25) -> np.ndarray:
    """Resonant decaying harmonic chime strike."""
    attack = np.minimum(t_local / 0.008, 1.0)
    decay = np.exp(-t_local / 0.18)
    tone = (
        0.60 * np.sin(2.0 * np.pi * base_hz * t_local)
        + 0.25 * np.sin(2.0 * np.pi * 2.0 * base_hz * t_local)
        + 0.15 * np.sin(2.0 * np.pi * 2.756 * base_hz * t_local)
    )
    return attack * decay * tone


def synthesize_all_tracks() -> dict[str, np.ndarray]:
    """Generate all 6 raw float64 tracks before applying SHARED_EXPORT_GAIN."""
    t = np.arange(N_SAMPLES, dtype=np.float64) / SAMPLE_RATE
    rng = np.random.default_rng(SEED)

    # 1. SER: Excited / Fast (high f0 ~245 Hz, wide std, fast ~5.0 Hz syllable rate, minimal pause)
    f0_exc = 245.0 + 42.0 * np.sin(2.0 * np.pi * 1.85 * t) + 18.0 * np.cos(2.0 * np.pi * 4.1 * t)
    exc_centers = [0.16 + 0.19 * k for k in range(12)]  # 12 syllables in 2.4 s -> ~5.0 Hz
    exc_widths = [0.068] * len(exc_centers)
    env_exc = 0.14 + 0.86 * _syllable_envelope(t, exc_centers, exc_widths)
    sig_exc = 0.94 * _fade_edges(
        _synth_formant_voice(t, f0_exc, formant_scale=1.14, harmonic_decay=0.52) * env_exc
    )

    # 2. SER: Calm / Slow (low steady f0 ~128 Hz, narrow std, slow ~2.1 Hz syllable rate, gentle pauses)
    f0_calm = 128.0 + 9.0 * np.sin(2.0 * np.pi * 0.65 * t)
    calm_centers = [0.28, 0.74, 1.20, 1.66, 2.12]  # 5 slow syllables in 2.4 s -> ~2.08 Hz
    calm_widths = [0.092] * len(calm_centers)
    env_calm = 0.02 + 0.98 * _syllable_envelope(t, calm_centers, calm_widths)
    sig_calm = 0.72 * _fade_edges(
        _synth_formant_voice(t, f0_calm, formant_scale=0.92, harmonic_decay=0.98) * env_calm
    )

    # 3. SER: Hesitant / Pause (mid f0 ~160 Hz with jitter + rising tails, ~48% silent pauses)
    jitter = 3.2 * np.sin(2.0 * np.pi * 23.0 * t) + 2.4 * np.cos(2.0 * np.pi * 37.0 * t)
    f0_hes = 158.0 + 18.0 * (t / DURATION_S) + jitter
    hes_centers = [0.22, 0.95, 1.68, 2.18]  # 4 isolated hesitant fragments separated by long silences
    hes_widths = [0.072, 0.068, 0.070, 0.065]
    env_hes = _syllable_envelope(t, hes_centers, hes_widths)
    env_hes = np.where(env_hes < 0.06, 0.0, env_hes)
    sig_hes = 0.68 * _fade_edges(
        _synth_formant_voice(t, f0_hes, formant_scale=1.00, harmonic_decay=0.78) * env_hes
    )

    # 4. Scene: Alarm + Voice (linear superposition x(t) = s_voice(t) + s_alarm(t))
    f0_sc = 148.0 + 16.0 * np.sin(2.0 * np.pi * 0.95 * t)
    sc_voice = 0.56 * _synth_formant_voice(t, f0_sc, formant_scale=1.0, harmonic_decay=0.80) * (
        0.15 + 0.85 * _syllable_envelope(t, [0.25, 0.65, 1.05, 1.45, 1.85, 2.20], [0.11] * 6)
    )
    sc_alarm = np.zeros(N_SAMPLES, dtype=np.float64)
    for start_s in (0.20, 0.62, 1.04, 1.46, 1.88):
        s_idx = int(round(start_s * SAMPLE_RATE))
        e_idx = min(N_SAMPLES, s_idx + int(round(0.11 * SAMPLE_RATE)))
        t_loc = np.arange(e_idx - s_idx, dtype=np.float64) / SAMPLE_RATE
        sc_alarm[s_idx:e_idx] += 0.44 * _synth_alarm_burst(t_loc)
    sig_alarm_voice = _fade_edges(sc_voice + sc_alarm)
    # Keep scene amplitudes in the original synthesis scale before the common export gain.

    # 5. Scene: Rain ambience + Resonant Chimes
    white = rng.standard_normal(N_SAMPLES)
    fft_w = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(N_SAMPLES, d=1.0 / SAMPLE_RATE)
    rain_bp = np.exp(-0.5 * ((freqs - 2400.0) / 1400.0) ** 2) * (freqs >= 350.0)
    rain = np.fft.irfft(fft_w * rain_bp, n=N_SAMPLES)
    rain /= np.max(np.abs(rain)) + 1e-12
    rain *= 0.24 * (0.85 + 0.15 * np.sin(2.0 * np.pi * 0.45 * t))

    chimes = np.zeros(N_SAMPLES, dtype=np.float64)
    for start_s, f_note in ((0.22, 523.25), (0.78, 659.25), (1.34, 783.99), (1.86, 1046.50)):
        s_idx = int(round(start_s * SAMPLE_RATE))
        e_idx = min(N_SAMPLES, s_idx + int(round(0.55 * SAMPLE_RATE)))
        t_loc = np.arange(e_idx - s_idx, dtype=np.float64) / SAMPLE_RATE
        chimes[s_idx:e_idx] += 0.64 * _synth_chime_strike(t_loc, base_hz=f_note)
    sig_rain_chime = _fade_edges(rain + chimes)


    # 6. Temporal Order Diagnostic: Half 1 = A (Alarm) -> B (Chime); Half 2 = B (Chime) -> A (Alarm)
    half = N_SAMPLES // 2  # 19200 samples = 1.2 s each
    half_ab = np.zeros(half, dtype=np.float64)
    half_ba = np.zeros(half, dtype=np.float64)
    dur_a = int(round(0.28 * SAMPLE_RATE))
    dur_b = int(round(0.42 * SAMPLE_RATE))
    event_a = 0.82 * _synth_alarm_burst(np.arange(dur_a, dtype=np.float64) / SAMPLE_RATE)
    event_b = 0.82 * _synth_chime_strike(np.arange(dur_b, dtype=np.float64) / SAMPLE_RATE, base_hz=523.25)

    # Half 1 (A -> B): A at 0.14 s, B at 0.60 s
    a1_s = int(round(0.14 * SAMPLE_RATE))
    b1_s = int(round(0.60 * SAMPLE_RATE))
    half_ab[a1_s : a1_s + dur_a] += event_a
    half_ab[b1_s : b1_s + dur_b] += event_b

    # Half 2 (B -> A): B at 0.14 s, A at 0.74 s
    b2_s = int(round(0.14 * SAMPLE_RATE))
    a2_s = int(round(0.74 * SAMPLE_RATE))
    half_ba[b2_s : b2_s + dur_b] += event_b
    half_ba[a2_s : a2_s + dur_a] += event_a

    sig_ab_ba = np.concatenate([_fade_edges(half_ab, 160), _fade_edges(half_ba, 160)])

    return {
        "ch07_ser_excited_fast.wav": sig_exc,
        "ch07_ser_calm_slow.wav": sig_calm,
        "ch07_ser_hesitant_pause.wav": sig_hes,
        "ch07_scene_alarm_plus_voice.wav": sig_alarm_voice,
        "ch07_scene_rain_plus_chime.wav": sig_rain_chime,
        "ch07_temporal_order_ab_vs_ba.wav": sig_ab_ba,
    }


def encode_wav_bytes(
    signal: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    export_gain: float = SHARED_EXPORT_GAIN,
) -> tuple[bytes, float, float]:
    """Encode a 1D float64 signal to 16-bit mono PCM WAV using explicit shared export gain."""
    scaled = np.asarray(signal, dtype=np.float64) * export_gain
    peak = float(np.max(np.abs(scaled)))
    if peak >= 0.999:
        raise ValueError(f"clipping risk with shared_export_gain={export_gain}: peak={peak:.4f}")
    rms = math.sqrt(float(np.mean(scaled * scaled)))
    pcm = np.round(scaled * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    rms_dbfs = round(20.0 * math.log10(max(rms, 1e-12)), 3)
    peak_dbfs = round(20.0 * math.log10(max(peak, 1e-12)), 3)
    return buf.getvalue(), rms_dbfs, peak_dbfs


def build_expected_assets() -> tuple[dict[str, bytes], dict]:
    """Build exact deterministic WAV bytes and MANIFEST metadata dictionary."""
    tracks = synthesize_all_tracks()
    wav_bytes: dict[str, bytes] = {}
    entries: list[dict] = []
    for fname, desc in WAV_SPECS:
        raw, rms_dbfs, peak_dbfs = encode_wav_bytes(tracks[fname], SAMPLE_RATE, SHARED_EXPORT_GAIN)
        wav_bytes[fname] = raw
        entries.append({
            "filename": fname,
            "sha256": hashlib.sha256(raw).hexdigest(),
            "n_samples": int(tracks[fname].size),
            "duration_s": round(tracks[fname].size / SAMPLE_RATE, 4),
            "rms_dbfs": rms_dbfs,
            "peak_dbfs": peak_dbfs,
            "description": desc,
        })
    manifest = {
        "generator_inputs": input_digests(INPUTS),
        "schema_version": "1.0",
        "chapter": "ch07",
        "sample_rate": SAMPLE_RATE,
        "seed": SEED,
        "shared_export_gain": SHARED_EXPORT_GAIN,
        "normalization_policy": "shared_explicit_export_gain_no_per_file_peak_norm",
        "files": entries,
    }
    return wav_bytes, manifest


def generate_or_check(*, check: bool = False, out_dir: Path = AUDIO_DIR) -> int:
    expected_members = [fname for fname, _ in WAV_SPECS] + ["MANIFEST.json"]
    target_dir = validate_asset_directory(out_dir, expected_members, check=check)
    wav_bytes, expected_manifest = build_expected_assets()

    if check:
        manifest_path = target_dir / "MANIFEST.json"
        actual_manifest = strict_json_loads(manifest_path.read_bytes())
        if not same_metadata(actual_manifest, expected_manifest, allow_int_for_float=False):
            print("CH07 AUDIO CHECK FAILED: MANIFEST.json metadata mismatch", file=sys.stderr)
            return 1
        for fname, expected_raw in wav_bytes.items():
            actual_raw = (target_dir / fname).read_bytes()
            if actual_raw != expected_raw:
                print(f"CH07 AUDIO CHECK FAILED: byte mismatch in {fname}", file=sys.stderr)
                return 1
        print(
            f"CH07 AUDIO CHECK PASSED: {len(wav_bytes)} WAV files + MANIFEST.json verified "
            f"(shared gain={SHARED_EXPORT_GAIN})."
        )
        return 0

    target_dir.mkdir(parents=True, exist_ok=True)
    for fname, raw in wav_bytes.items():
        wav_path = validate_parent_chain(target_dir / fname)
        wav_path.write_bytes(raw)
    write_json_report(target_dir / "MANIFEST.json", expected_manifest)
    print(
        f"Generated {len(wav_bytes)} Chapter 7 WAV files + MANIFEST.json in {target_dir} "
        f"(shared gain={SHARED_EXPORT_GAIN})."
    )
    return 0


def format_listening_guide(lang: str = "zh") -> str:
    """Return structured 3-sentence blind-listening guides & timestamps for Chapter 7 WAVs."""
    if lang not in ("zh", "en"):
        raise ValueError(f"Unsupported lang: {lang!r}")
    if lang == "en":
        return "\n".join(
            [
                "=== Chapter 7 Blind-Listening Guide (Shared Export Gain = 0.55, 16 kHz) ===",
                "",
                "[Group A: Paralinguistic SER Prosody Contrast (3 Tracks)]",
                "  Files: ch07_ser_excited_fast.wav -> ch07_ser_calm_slow.wav -> ch07_ser_hesitant_pause.wav",
                "  1. Play all three 2.40 s clips back-to-back without touching volume: excited packs 12 rapid syllables starting at 0.16 s (every 0.19 s, ~245 Hz f0), calm slows to 5 smooth syllables at 0.28, 0.74, 1.20, 1.66, 2.12 s (~128 Hz f0), and hesitant breaks into 4 isolated fragments at 0.22, 0.95, 1.68, 2.18 s.",
                "  2. Listen for how speaking rate, pitch range, spectral brightness, and ~48% silent pauses carry emotion even when every clip uses the exact same 4-vowel sequence (zero lexical content!).",
                "  3. This explains why text-only transcripts miss sarcasm/hesitation and why SER requires acoustic prosody encoders plus speaker z-normalization (Ch 7 §7.3, E07-07..09).",
                "",
                "[Group B: Polyphonic Acoustic Scenes (2 Tracks)]",
                "  Files: ch07_scene_alarm_plus_voice.wav -> ch07_scene_rain_plus_chime.wav",
                "  1. In ch07_scene_alarm_plus_voice.wav track the 5 sharp dual-tone alarm pulses (2480+2960 Hz) at 0.20, 0.62, 1.04, 1.46, 1.88 s cutting across the 6 voiced speech syllables (0.25-2.20 s).",
                "  2. In ch07_scene_rain_plus_chime.wav listen for 4 resonant harmonic chimes (C5-E5-G5-C6) struck at 0.22, 0.78, 1.34, 1.86 s ringing out above broadband rain ambience.",
                "  3. Overlapping polyphonic events expose why clip-level tagging loses onset/offset timestamps and why frame-level SED + cross-modal grounding are needed (Ch 7 §7.1.2 & §7.2.3).",
                "",
                "[Group C: Temporal Order Blindness Probe (A->B vs. B->A)]",
                "  File: ch07_temporal_order_ab_vs_ba.wav (2.40 s = two 1.20 s halves)",
                "  1. Compare Half 1 (0.00-1.20 s: high alarm at 0.14 s followed by 523 Hz chime at 0.60 s) against Half 2 (1.20-2.40 s: chime first at 1.34 s followed by alarm at 1.94 s).",
                "  2. Your ear trivially hears the reversed order ('BEEP-ding' vs. 'ding-BEEP'), yet global mean-pooled spectra of both halves have cosine similarity > 0.999 (Eq. 7-7).",
                "  3. Any audio encoder or projector that collapses time before LLM reasoning suffers severe temporal-order blindness (Ch 7 §7.2.3, E07-05).",
            ]
        )
    return "\n".join(
        [
            "=== 第 7 章盲听指南（共享导出增益 = 0.55，16 kHz）===",
            "",
            "[A 组：副语言 SER 韵律对比（3 条音轨）]",
            "  文件：ch07_ser_excited_fast.wav -> ch07_ser_calm_slow.wav -> ch07_ser_hesitant_pause.wav",
            "  1. 固定音量连续播放三段 2.40 s 音频：激动版从 0.16 s 起包含 12 个快节奏音节（间隔 0.19 s，基频约 245 Hz），平静版放慢至 0.28、0.74、1.20、1.66、2.12 s 的 5 个平滑音节（基频约 128 Hz），犹豫版在 0.22、0.95、1.68、2.18 s 拆分为 4 个孤立片段。",
            "  2. 注意在三段使用完全相同的 4 元音序列（零词汇语义）时，语速、音域、谱亮度与约 48% 静音停顿如何独立承载情绪线索。",
            "  3. 这解释了为何纯文本转写会丢失讽刺与犹豫，以及 SER 为何需要声学韵律编码器与说话人 z 归一化（第 7 章 §7.3，E07-07..09）。",
            "",
            "[B 组：复调声学场景（2 条音轨）]",
            "  文件：ch07_scene_alarm_plus_voice.wav -> ch07_scene_rain_plus_chime.wav",
            "  1. 在 ch07_scene_alarm_plus_voice.wav 中追踪 0.20、0.62、1.04、1.46、1.88 s 的 5 次双音警报脉冲（2480+2960 Hz）如何横穿 6 个浊音元音音节（0.25-2.20 s）。",
            "  2. 在 ch07_scene_rain_plus_chime.wav 中聆听 0.22、0.78、1.34、1.86 s 敲响的 4 声谐波风铃（C5-E5-G5-C6）如何在宽带雨声背景上持续衰减。",
            "  3. 重叠复调事件揭示了整段级标签会丢失起止时间戳，因此需要帧级 SED 与跨模态时间对齐（第 7 章 §7.1.2 与 §7.2.3）。",
            "",
            "[C 组：时序盲诊断探针（A->B 对比 B->A）]",
            "  文件：ch07_temporal_order_ab_vs_ba.wav（2.40 s = 两段 1.20 s 半区）",
            "  1. 对比前半段（0.00-1.20 s：0.14 s 高频警报后接 0.60 s 523 Hz 风铃）与后半段（1.20-2.40 s：1.34 s 风铃先响后接 1.94 s 警报）。",
            "  2. 人耳能瞬间分辨反转顺序（“嘀-叮”对比“叮-嘀”），但两半的全局均值池化频谱余弦相似度超过 0.999（式 7-7）。",
            "  3. 任何在送入 LLM 推理前把时间维度塌缩掉的音频编码器或投影层都会遭遇严重的时序盲区（第 7 章 §7.2.3，E07-05）。",
        ]
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify on-disk WAVs and MANIFEST.json byte-for-byte.",
    )
    parser.add_argument(
        "--guide",
        action="store_true",
        help="Print structured blind-listening instructions and timestamps.",
    )
    parser.add_argument(
        "--lang",
        choices=("zh", "en"),
        default="zh",
        help="Language for --guide output (default: zh).",
    )
    args = parser.parse_args(argv)
    if args.guide:
        print(format_listening_guide(lang=args.lang))
        return 0
    return generate_or_check(check=args.check)


if __name__ == "__main__":
    raise SystemExit(main())
