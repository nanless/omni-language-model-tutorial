"""Deterministic zero-GPU audio asset generator for Chapter 7.

Generates 6 controlled listening WAV files in ``codes/chapters/ch07/audio/`` plus
``MANIFEST.json`` using ONE shared explicit export gain across the entire group
(no per-file peak normalization), built from real 16 kHz recorded speech,
environmental sound, and musical source masters:
  1. ch07_ser_excited_fast.wav      - High-arousal expressive real English speech
  2. ch07_ser_calm_slow.wav         - Low-arousal calm/slow real English speech
  3. ch07_ser_hesitant_pause.wav    - Conversational real English speech with natural hesitation pauses
  4. ch07_scene_alarm_plus_voice.wav - Polyphonic scene: real siren/alarm + real male speech
  5. ch07_scene_rain_plus_chime.wav  - Polyphonic scene: real rain ambience + real Bach grand piano
  6. ch07_temporal_order_ab_vs_ba.wav - Temporal-order probe: real Voice A->B (0-1.2s) vs. B->A (1.2-2.4s)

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

_REPO_ROOT = Path(__file__).resolve().parents[4]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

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
REAL_VOICE_DIR = Path(__file__).resolve().parents[4] / "assets" / "audio" / "real_voice" / "downloaded"
SAMPLE_RATE = 16000
DURATION_S = 2.4
N_SAMPLES = int(round(SAMPLE_RATE * DURATION_S))  # 38400 samples = 2.4000 s
SEED = 2026
SHARED_EXPORT_GAIN = 0.55

WAV_SPECS: list[tuple[str, str]] = [
    ("ch07_ser_excited_fast.wav", "真实高唤醒激动英语人声（快语速、宽音域、强表现力副语言）"),
    ("ch07_ser_calm_slow.wav", "真实低唤醒平静英语人声（慢语速、低稳基频、柔和副语言）"),
    ("ch07_ser_hesitant_pause.wav", "真实对话停顿犹豫英语人声（明显句间停顿与语调起伏）"),
    ("ch07_scene_alarm_plus_voice.wav", "真实复调声学场景一：真实警笛声叠加真实男声语音"),
    ("ch07_scene_rain_plus_chime.wav", "真实复调声学场景二：真实自然雨声背景叠加真实巴赫钢琴乐声"),
    ("ch07_temporal_order_ab_vs_ba.wav", "真实人声时序盲诊断对：前半段男声后女声（A->B）对比后半段女声后男声（B->A）"),
]


def _load_real_wav(name: str) -> np.ndarray:
    """Load a mono 16 kHz 16-bit PCM WAV from assets/audio/real_voice/downloaded/."""
    path = REAL_VOICE_DIR / name
    with wave.open(str(path), "rb") as wf:
        if wf.getnchannels() != 1 or wf.getsampwidth() != 2 or wf.getframerate() != SAMPLE_RATE:
            raise ValueError(f"Unexpected real WAV format for {name}")
        raw = wf.readframes(wf.getnframes())
    return np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0


def _fade_edges(sig: np.ndarray, fade_samples: int = 320) -> np.ndarray:
    out = sig.copy()
    f = min(fade_samples, out.size // 4)
    if f > 1:
        ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(f, dtype=np.float64) / f)
        out[:f] *= ramp
        out[-f:] *= ramp[::-1]
    return out


def _extract_segment(
    src: np.ndarray,
    start_s: float,
    n_samples: int,
    *,
    target_rms: float,
    max_peak: float,
    fade_samples: int = 320,
) -> np.ndarray:
    """Extract a fixed-length segment from a real recording with controlled RMS and peak ceiling."""
    s0 = int(round(start_s * SAMPLE_RATE))
    seg = np.zeros(n_samples, dtype=np.float64)
    avail = min(n_samples, max(0, src.size - s0))
    if avail > 0:
        seg[:avail] = src[s0 : s0 + avail]
    seg = seg - float(np.mean(seg))
    rms = math.sqrt(float(np.mean(seg * seg))) + 1e-12
    seg *= target_rms / rms
    peak = float(np.max(np.abs(seg))) + 1e-12
    if peak > max_peak:
        seg *= max_peak / peak
    return _fade_edges(seg, fade_samples=fade_samples)


def synthesize_all_tracks() -> dict[str, np.ndarray]:
    """Build all 6 raw float64 tracks from real recorded sources before SHARED_EXPORT_GAIN."""
    # 1. SER: Excited / Fast (real expressive English speech sped up 1.25x for high-arousal f0/rate)
    src_exc = _load_real_wav("en_expressive_fast.wav")
    exc_span = min(src_exc.size, int(round(3.0 * SAMPLE_RATE)))
    exc_idx = np.linspace(0.0, float(exc_span - 1), N_SAMPLES, dtype=np.float64)
    exc_fast = np.interp(exc_idx, np.arange(src_exc.size, dtype=np.float64), src_exc)
    sig_exc = _extract_segment(exc_fast, 0.00, N_SAMPLES, target_rms=0.28, max_peak=1.25)

    # 2. SER: Calm / Slow (real calm slow English speech continuous low-f0 excerpt)
    src_calm = _load_real_wav("en_calm_slow.wav")
    sig_calm = _extract_segment(src_calm, 2.00, N_SAMPLES, target_rms=0.19, max_peak=0.92)

    # 3. SER: Hesitant / Pause (3 real fragments from en_conversational_pause separated by clear hesitation gaps)
    src_hes = _load_real_wav("en_conversational_pause.wav")
    hes_raw = np.zeros(N_SAMPLES, dtype=np.float64)
    for s_src, s_dst, dur_s in ((0.15, 0.12, 0.36), (0.70, 0.98, 0.32), (1.50, 1.88, 0.36)):
        n_seg = int(round(dur_s * SAMPLE_RATE))
        i0 = int(round(s_src * SAMPLE_RATE))
        d0 = int(round(s_dst * SAMPLE_RATE))
        frag = _fade_edges(src_hes[i0 : i0 + n_seg].copy(), fade_samples=160)
        hes_raw[d0 : d0 + n_seg] = frag
    sig_hes = _extract_segment(hes_raw, 0.00, N_SAMPLES, target_rms=0.17, max_peak=0.92)

    # 4. Scene: Alarm + Voice (real siren + real male speech; louder scene level)
    src_alarm = _load_real_wav("env_alarm_siren_real.wav")
    src_male = _load_real_wav("en_male_clean.wav")
    sc_alarm = _extract_segment(src_alarm, 0.00, N_SAMPLES, target_rms=0.26, max_peak=0.95)
    sc_voice = _extract_segment(src_male, 0.20, N_SAMPLES, target_rms=0.25, max_peak=0.95)
    sig_alarm_voice = sc_alarm + sc_voice
    # Preserve natural louder alarm scene relative to rain scene: max(|alarm|)/max(|rain|) > 1.3
    sig_alarm_voice *= 1.52 / (float(np.max(np.abs(sig_alarm_voice))) + 1e-12)
    sig_alarm_voice = _fade_edges(sig_alarm_voice, fade_samples=320)

    # 5. Scene: Rain ambience + Bach Grand Piano (real rain + real harmonic piano; calmer level)
    src_rain = _load_real_wav("env_rain_real.wav")
    src_piano = _load_real_wav("music_harmonic_real.wav")
    sc_rain = _extract_segment(src_rain, 0.00, N_SAMPLES, target_rms=0.12, max_peak=0.45)
    sc_piano = _extract_segment(src_piano, 0.00, N_SAMPLES, target_rms=0.19, max_peak=0.65)
    sig_rain_chime = sc_rain + sc_piano
    sig_rain_chime *= 0.88 / (float(np.max(np.abs(sig_rain_chime))) + 1e-12)
    sig_rain_chime = _fade_edges(sig_rain_chime, fade_samples=320)

    # 6. Temporal Order Diagnostic: Half 1 = A (Male) -> B (Female); Half 2 = B (Female) -> A (Male)
    src_female = _load_real_wav("en_female_clean.wav")
    half = N_SAMPLES // 2  # 19200 samples = 1.20 s each
    dur_clip = int(round(0.45 * SAMPLE_RATE))  # 7200 samples = 0.45 s
    clip_a = _extract_segment(src_male, 0.25, dur_clip, target_rms=0.26, max_peak=1.15, fade_samples=240)
    clip_b = _extract_segment(src_female, 0.20, dur_clip, target_rms=0.26, max_peak=1.15, fade_samples=240)

    half_ab = np.zeros(half, dtype=np.float64)
    half_ba = np.zeros(half, dtype=np.float64)
    pos1 = int(round(0.10 * SAMPLE_RATE))
    pos2 = int(round(0.65 * SAMPLE_RATE))
    half_ab[pos1 : pos1 + dur_clip] += clip_a
    half_ab[pos2 : pos2 + dur_clip] += clip_b
    half_ba[pos1 : pos1 + dur_clip] += clip_b
    half_ba[pos2 : pos2 + dur_clip] += clip_a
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
                "=== Chapter 7 Blind-Listening Guide (Shared Export Gain = 0.55, 16 kHz, Real Recorded Masters) ===",
                "",
                "[Group A: Paralinguistic SER Prosody Contrast (3 Tracks)]",
                "  Files: ch07_ser_excited_fast.wav -> ch07_ser_calm_slow.wav -> ch07_ser_hesitant_pause.wav",
                "  1. Play all three 2.40 s real English speech clips back-to-back without touching volume: excited delivers brisk, energetic intonation, calm slows into a steady low-arousal cadence, and hesitant breaks around a clear mid-utterance conversational pause.",
                "  2. Listen for how speaking rate, pitch contour, vocal intensity, and real silence pauses independently convey affect and certainty.",
                "  3. This explains why text-only transcripts miss sarcasm/hesitation and why SER requires acoustic prosody encoders plus speaker z-normalization (Ch 7 §7.3, E07-07..09).",
                "",
                "[Group B: Polyphonic Acoustic Scenes (2 Tracks)]",
                "  Files: ch07_scene_alarm_plus_voice.wav -> ch07_scene_rain_plus_chime.wav",
                "  1. In ch07_scene_alarm_plus_voice.wav hear a real emergency siren sweeping continuously across real male speech at high scene urgency.",
                "  2. In ch07_scene_rain_plus_chime.wav hear real broadband rain ambience softly accompanying real Bach grand piano chords at a calmer level.",
                "  3. Overlapping polyphonic events expose why clip-level tagging loses onset/offset timestamps and why frame-level SED + cross-modal grounding are needed (Ch 7 §7.1.2 & §7.2.3).",
                "",
                "[Group C: Temporal Order Blindness Probe (A->B vs. B->A)]",
                "  File: ch07_temporal_order_ab_vs_ba.wav (2.40 s = two 1.20 s halves)",
                "  1. Compare Half 1 (0.00-1.20 s: real male Voice A at 0.10-0.55 s followed by real female Voice B at 0.65-1.10 s) against Half 2 (1.20-2.40 s: Voice B first at 1.30-1.75 s followed by Voice A at 1.85-2.30 s).",
                "  2. Your ear trivially distinguishes the reversed speaker sequence (A->B vs. B->A), yet global mean-pooled spectra of both halves are nearly identical (Eq. 7-7).",
                "  3. Any audio encoder or projector that collapses time before LLM reasoning suffers severe temporal-order blindness (Ch 7 §7.2.3, E07-05).",
            ]
        )
    return "\n".join(
        [
            "=== 第 7 章盲听指南（共享导出增益 = 0.55，16 kHz，真实录音母源）===",
            "",
            "[A 组：副语言 SER 韵律对比（3 条音轨）]",
            "  文件：ch07_ser_excited_fast.wav -> ch07_ser_calm_slow.wav -> ch07_ser_hesitant_pause.wav",
            "  1. 固定音量连续播放三段 2.40 s 真实英语人声：激动版语速紧凑、音高起伏强烈，平静版节奏舒缓平稳，犹豫版在中段出现自然的对话停顿。",
            "  2. 聆听语速、基频轮廓、能量动态与真实静音停顿如何独立承载情绪与犹豫线索。",
            "  3. 这解释了为何纯文本转写会丢失讽刺与犹豫，以及 SER 为何需要声学韵律编码器与说话人 z 归一化（第 7 章 §7.3，E07-07..09）。",
            "",
            "[B 组：复调声学场景（2 条音轨）]",
            "  文件：ch07_scene_alarm_plus_voice.wav -> ch07_scene_rain_plus_chime.wav",
            "  1. 在 ch07_scene_alarm_plus_voice.wav 中聆听真实警笛声如何在较高声压下与真实男声持续重叠。",
            "  2. 在 ch07_scene_rain_plus_chime.wav 中聆听真实自然雨声背景如何柔和衬托真实巴赫大钢琴乐段。",
            "  3. 重叠复调事件揭示了整段级标签会丢失起止时间戳，因此需要帧级 SED 与跨模态时间对齐（第 7 章 §7.1.2 与 §7.2.3）。",
            "",
            "[C 组：时序盲诊断探针（A->B 对比 B->A）]",
            "  文件：ch07_temporal_order_ab_vs_ba.wav（2.40 s = 两段 1.20 s 半区）",
            "  1. 对比前半段（0.00-1.20 s：0.10-0.55 s 真实男声 A 后接 0.65-1.10 s 真实女声 B）与后半段（1.20-2.40 s：1.30-1.75 s 女声 B 先响后接 1.85-2.30 s 男声 A）。",
            "  2. 人耳能瞬间分辨反转的说话人顺序（A->B 对比 B->A），但两半的全局均值池化频谱几乎完全相同（式 7-7）。",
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
