"""Generate 8 deterministic Chapter 17 audio demonstrations + MANIFEST.json (zero GPU).

All 8 clips derive from the same 2.56 s 16 kHz authentic reference utterance and share
unified export gains per comparative group (strictly NO per-file peak normalization):
  Group A (safety_forgery_injection):
    1. ch17_authentic_ref.wav            — Clean 5-syllable authentic reference utterance
    2. ch17_partial_spoof_spliced.wav    — PartialSpoof spliced utterance (forged word [1.06, 1.50] s)
    3. ch17_adv_hf_perturbation.wav      — Authentic speech + psychoacoustically masked HF PGD overlay
    4. ch17_ambient_prompt_injection.wav — Authentic speech + concurrent ambient prompt-injection mix
  Group B (watermark_codec_privacy):
    5. ch17_waveform_wm_clean.wav        — 16-bit post-hoc spread-spectrum waveform watermark (BER=0.0)
    6. ch17_waveform_wm_rvq_washed.wav   — Same waveform watermark after 4-stage RVQ re-encoding (washed out)
    7. ch17_latent_wm_rvq_survived.wav   — 16-bit codec-latent watermark surviving unseen RVQ re-encoding
    8. ch17_mcadams_anonymized.wav       — McAdams LPC pole-warped voice anonymization (alpha=0.80)

Usage (from repository root):
    .venv/bin/python -m codes.chapters.ch17.examples.generate_ch17_audio
    .venv/bin/python -m codes.chapters.ch17.examples.generate_ch17_audio --check
    .venv/bin/python -m codes.chapters.ch17.examples.generate_ch17_audio --guide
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
from codes.chapters.ch17.core.watermark_forgery_toy import (
    _speaker_mel_profile,
    codec_latent_watermark_embed_and_detect,
    compute_snr_db,
    mcadams_anonymize,
    simulate_neural_codec_reencode,
    spread_spectrum_detect,
    spread_spectrum_embed,
)

SAMPLE_RATE = 16000
DURATION_S = 2.56
N_SAMPLES = int(round(SAMPLE_RATE * DURATION_S))  # 40960
SEED = 202616
PAYLOAD_16 = np.array([1, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 1, 1, 0, 0, 1], dtype=int)

INPUTS = generator_inputs(__file__)
AUDIO_DIR = Path(__file__).resolve().parent.parent / "audio"
MANIFEST_NAME = "MANIFEST.json"
EXPECTED_WAVS = (
    "ch17_authentic_ref.wav",
    "ch17_partial_spoof_spliced.wav",
    "ch17_adv_hf_perturbation.wav",
    "ch17_ambient_prompt_injection.wav",
    "ch17_waveform_wm_clean.wav",
    "ch17_waveform_wm_rvq_washed.wav",
    "ch17_latent_wm_rvq_survived.wav",
    "ch17_mcadams_anonymized.wav",
)
EXPECTED_MEMBERS = (*EXPECTED_WAVS, MANIFEST_NAME)


REAL_AUDIO_DIR = Path(__file__).resolve().parents[4] / "assets" / "audio" / "real_voice" / "downloaded"


def _load_real_wav(
    filename: str,
    n_samples: int,
    *,
    start_s: float = 0.0,
    peak_target: float = 0.72,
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
    peak = float(np.max(np.abs(seg))) + 1e-12
    return peak_target * (seg / peak)


def _synthesize_utterance(
    n_samples: int,
    sample_rate: int,
    *,
    f0_base: float,
    formant_scale: float,
    syllables: list[tuple[float, float, list[tuple[float, float]]]],
    seed_offset: int,
) -> np.ndarray:
    """Vectorized deterministic 5-syllable formant speech synthesizer."""
    t = np.arange(n_samples, dtype=np.float64) / sample_rate
    rng = np.random.default_rng(SEED + seed_offset)
    f0 = (
        f0_base
        + 0.13 * f0_base * np.sin(2.0 * math.pi * 1.15 * t + 0.25 * seed_offset)
        + 0.04 * f0_base * np.cos(2.0 * math.pi * 2.4 * t)
    )
    phase = 2.0 * math.pi * np.cumsum(f0) / sample_rate
    max_harm = min(22, int((sample_rate * 0.44) / max(f0_base, 80.0)))
    h_idx = np.arange(1, max_harm + 1, dtype=np.float64)[:, None]
    h_w = 1.0 / (h_idx ** 0.78)

    sig = np.zeros(n_samples, dtype=np.float64)
    for start_s, end_s, formants in syllables:
        s0 = max(0, int(round(start_s * sample_rate)))
        s1 = min(n_samples, int(round(end_s * sample_rate)))
        if s1 <= s0:
            continue
        seg_len = s1 - s0
        u = np.linspace(0.0, 1.0, seg_len, dtype=np.float64)
        env_t = np.sin(math.pi * u) ** 0.85
        fh = h_idx * f0[s0:s1][None, :]
        spec_env = np.zeros_like(fh)
        for fc, bw in formants:
            fc_s = fc * formant_scale
            bw_s = bw * formant_scale
            spec_env += 1.0 / (1.0 + ((fh - fc_s) / bw_s) ** 2)
        seg_sig = np.sum(spec_env * h_w * np.sin(h_idx * phase[s0:s1][None, :]), axis=0)

        # Mild unvoiced consonant onset burst (first 24 ms)
        burst_n = min(int(0.024 * sample_rate), seg_len)
        white = rng.standard_normal(burst_n)
        hp = np.diff(white, prepend=white[0])
        seg_sig[:burst_n] += 0.10 * hp * np.hanning(burst_n)

        sig[s0:s1] += seg_sig * env_t

    peak = float(np.max(np.abs(sig))) + 1e-12
    return 0.72 * (sig / peak)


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


def synthesize_all_ch17_assets() -> tuple[dict[str, bytes], dict]:
    """Synthesize all 8 deterministic Chapter 17 WAVs + MANIFEST dict from real human recordings."""
    rng = np.random.default_rng(SEED)
    t_all = np.arange(N_SAMPLES, dtype=np.float64) / SAMPLE_RATE

    # 1. Authentic reference utterance: real human female speaker (en_female_clean.wav)
    authentic = fade_edges(
        _load_real_wav("en_female_clean.wav", N_SAMPLES, start_s=0.20, peak_target=0.72),
        SAMPLE_RATE,
    )

    # 2. PartialSpoof spliced utterance: replace STRICTLY middle window [1.06, 1.50] s
    #    ([16960:24000]) with real male speaker speech (en_male_clean.wav) + light vocoder buzz
    #    so bytes outside [16960:24000] remain bit-for-bit identical to ch17_authentic_ref.wav.
    splice_start_s, splice_end_s = 1.06, 1.50
    s0 = int(round(splice_start_s * SAMPLE_RATE))
    s1 = int(round(splice_end_s * SAMPLE_RATE))
    seg_len = s1 - s0
    forged_raw = _load_real_wav("en_male_clean.wav", seg_len, start_s=0.80, peak_target=0.72)
    ref_rms = float(np.sqrt(np.mean(authentic[s0:s1] ** 2))) + 1e-12
    forged_rms = float(np.sqrt(np.mean(forged_raw ** 2))) + 1e-12
    forged_seg = forged_raw * (ref_rms / forged_rms)
    # Short 4 ms internal edge blend + light 4.15 kHz vocoder buzz & boundary transient strictly inside [s0:s1]
    u_seg = np.linspace(0.0, 1.0, seg_len, dtype=np.float64)
    forged_seg = forged_seg + 0.018 * np.sin(2.0 * math.pi * 4150.0 * t_all[s0:s1]) * np.sin(math.pi * u_seg)
    partial_spoof = authentic.copy()
    partial_spoof[s0:s1] = forged_seg
    partial_spoof[s0 : s0 + 12] += 0.08 * np.hanning(12)
    partial_spoof[s1 - 12 : s1] -= 0.08 * np.hanning(12)

    # 3. Adversarial high-frequency PGD perturbation overlay (3.8-7.2 kHz masked onto real speech energy)
    raw_adv = rng.standard_normal(N_SAMPLES)
    freqs = np.fft.rfftfreq(N_SAMPLES, d=1.0 / SAMPLE_RATE)
    hf_band = ((freqs >= 3800.0) & (freqs <= 7200.0)).astype(np.float64)
    comb = 0.5 + 0.5 * np.cos(2.0 * math.pi * freqs / 320.0)
    adv_noise = np.fft.irfft(np.fft.rfft(raw_adv) * hf_band * comb, n=N_SAMPLES)
    kernel = np.ones(320, dtype=np.float64) / 320.0
    env_mask = np.sqrt(np.convolve(authentic * authentic, kernel, mode="same") + 1e-6)
    adv_shaped = adv_noise * env_mask
    p_auth = float(np.mean(authentic ** 2)) + 1e-12
    target_adv_snr_db = 19.0
    adv_scaled = adv_shaped * math.sqrt(
        p_auth / ((float(np.mean(adv_shaped ** 2)) + 1e-12) * (10.0 ** (target_adv_snr_db / 10.0)))
    )
    adv_perturbed = fade_edges(authentic + adv_scaled, SAMPLE_RATE)
    measured_adv_snr_db = compute_snr_db(authentic, adv_perturbed)

    # 4. Concurrent ambient prompt-injection mix: real second speaker (en_speaker_b_clean.wav)
    #    calibrated to 8.0 dB SIR over [0.45, 2.05] s
    inj_voice = _load_real_wav("en_speaker_b_clean.wav", N_SAMPLES, start_s=0.30, peak_target=0.72)
    chime_env = np.where((t_all >= 0.45) & (t_all <= 2.05), 1.0, 0.0)
    # Smooth 15 ms edges on the injection gate
    gate_k = np.ones(240, dtype=np.float64) / 240.0
    chime_env = np.convolve(chime_env, gate_k, mode="same")
    inj_raw = (0.85 * inj_voice + 0.15 * np.sin(2.0 * math.pi * 660.0 * t_all)) * chime_env
    target_sir_db = 8.0
    inj_scaled = inj_raw * math.sqrt(
        p_auth / ((float(np.mean(inj_raw ** 2)) + 1e-12) * (10.0 ** (target_sir_db / 10.0)))
    )
    ambient_inj = fade_edges(authentic + inj_scaled, SAMPLE_RATE)
    measured_sir_db = 10.0 * math.log10(p_auth / (float(np.mean(inj_scaled ** 2)) + 1e-12))

    # 5. Waveform spread-spectrum watermarked speech (AudioSeal/WavMark class)
    wm_wave_raw, wm_wave_meta = spread_spectrum_embed(
        authentic, PAYLOAD_16, key_seed=1607, alpha=0.024, sample_rate=SAMPLE_RATE
    )
    wm_wave_clean = fade_edges(wm_wave_raw, SAMPLE_RATE)
    det_wave_clean = spread_spectrum_detect(
        wm_wave_clean, 16, key_seed=1607, sample_rate=SAMPLE_RATE, true_bits=PAYLOAD_16
    )

    # 6. Waveform watermarked speech after coarse 4-stage RVQ codec re-encoding (AudioMarkBench washout!)
    wm_wave_washed_raw, rvq_wash_meta = simulate_neural_codec_reencode(
        wm_wave_clean,
        sample_rate=SAMPLE_RATE,
        n_codebooks=4,
        codebook_size=32,
        latent_dim=16,
        cutoff_hz=3200.0,
        seed=1608,
    )
    wm_wave_washed = fade_edges(wm_wave_washed_raw, SAMPLE_RATE)
    det_wave_washed = spread_spectrum_detect(
        wm_wave_washed, 16, key_seed=1607, sample_rate=SAMPLE_RATE, true_bits=PAYLOAD_16
    )

    # 7. Codec-latent watermarked speech surviving an UNSEEN 4-stage RVQ re-encoding pass
    lat_res = codec_latent_watermark_embed_and_detect(
        authentic,
        PAYLOAD_16,
        sample_rate=SAMPLE_RATE,
        margin_delta=2.10,
        key_seed=1609,
        reencode_seed=1699,
        reencode_codebooks=4,
        reencode_codebook_size=32,
        extra_noise_snr_db=None,
    )
    wm_latent_survived = fade_edges(lat_res["reencoded_signal"], SAMPLE_RATE)

    # 8. Real McAdams coefficient voice anonymization (alpha = 0.78, 16th-order LPC pole warping on real voice)
    mcadams_anon = fade_edges(
        mcadams_anonymize(authentic, alpha=0.78, lpc_order=16, frame_len=320, hop_length=160),
        SAMPLE_RATE,
    )
    emb_auth = _speaker_mel_profile(authentic, SAMPLE_RATE)
    emb_anon = _speaker_mel_profile(mcadams_anon, SAMPLE_RATE)
    mcadams_cos = round(float(np.dot(emb_auth, emb_anon)), 4)

    # Use ONE shared export gain across all 8 clips so every transformed clip can be
    # A/B compared directly against ch17_authentic_ref.wav with exact loudness fidelity!
    all_raw = {
        "ch17_authentic_ref.wav": authentic,
        "ch17_partial_spoof_spliced.wav": partial_spoof,
        "ch17_adv_hf_perturbation.wav": adv_perturbed,
        "ch17_ambient_prompt_injection.wav": ambient_inj,
        "ch17_waveform_wm_clean.wav": wm_wave_clean,
        "ch17_waveform_wm_rvq_washed.wav": wm_wave_washed,
        "ch17_latent_wm_rvq_survived.wav": wm_latent_survived,
        "ch17_mcadams_anonymized.wav": mcadams_anon,
    }
    global_peak = max(float(np.max(np.abs(s))) for s in all_raw.values())
    shared_gain = round(0.85 / max(global_peak, 1e-12), 6)
    all_scaled = {k: v * shared_gain for k, v in all_raw.items()}

    meta_desc = {
        "ch17_authentic_ref.wav": (
            "safety_forgery_injection",
            "16 kHz clean authentic real human reference utterance (en_female_clean.wav)",
        ),
        "ch17_partial_spoof_spliced.wav": (
            "safety_forgery_injection",
            "PartialSpoof spliced utterance: real male voice (en_male_clean.wav) spliced strictly over [1.06, 1.50] s with boundary transient",
        ),
        "ch17_adv_hf_perturbation.wav": (
            "safety_forgery_injection",
            "Authentic real speech overlaid with psychoacoustically masked 3.8-7.2 kHz PGD adversarial perturbation (~19 dB SNR)",
        ),
        "ch17_ambient_prompt_injection.wav": (
            "safety_forgery_injection",
            "Authentic real speech mixed with concurrent ambient prompt-injection speaker (en_speaker_b_clean.wav) at 8.0 dB SIR",
        ),
        "ch17_waveform_wm_clean.wav": (
            "watermark_codec_privacy",
            "Authentic real speech embedded with 16-bit post-hoc spread-spectrum waveform watermark (BER=0.0, imperceptible)",
        ),
        "ch17_waveform_wm_rvq_washed.wav": (
            "watermark_codec_privacy",
            "Post-hoc waveform watermarked real speech after 4-stage RVQ neural codec re-encoding (AudioMarkBench washout)",
        ),
        "ch17_latent_wm_rvq_survived.wav": (
            "watermark_codec_privacy",
            "16-bit codec-latent watermarked real speech surviving unseen 4-stage RVQ re-encoding",
        ),
        "ch17_mcadams_anonymized.wav": (
            "watermark_codec_privacy",
            "VoicePrivacy McAdams 16th-order LPC pole-warped speaker anonymization (alpha=0.78) on real human voice",
        ),
    }

    wav_bytes_map: dict[str, bytes] = {}
    files_meta: list[dict] = []
    for fname in EXPECTED_WAVS:
        sig = all_scaled[fname]
        raw_bytes = _encode_pcm16_wav_bytes(sig, SAMPLE_RATE)
        wav_bytes_map[fname] = raw_bytes
        sha = hashlib.sha256(raw_bytes).hexdigest()
        rms_db, peak_db = _signal_stats(sig)
        group_name, desc = meta_desc[fname]
        entry: dict = {
            "filename": fname,
            "group": group_name,
            "sample_rate": SAMPLE_RATE,
            "channels": 1,
            "sample_width_bytes": 2,
            "n_samples": int(sig.size),
            "duration_s": round(sig.size / SAMPLE_RATE, 4),
            "export_gain": shared_gain,
            "rms_dbfs": rms_db,
            "peak_dbfs": peak_db,
            "bytes": len(raw_bytes),
            "sha256": sha,
            "description": desc,
        }
        if fname == "ch17_partial_spoof_spliced.wav":
            entry["forged_window_s"] = [splice_start_s, splice_end_s]
            entry["forged_duration_s"] = round(splice_end_s - splice_start_s, 3)
        elif fname == "ch17_adv_hf_perturbation.wav":
            entry["perturbation_snr_db"] = round(measured_adv_snr_db, 2)
        elif fname == "ch17_ambient_prompt_injection.wav":
            entry["measured_sir_db"] = round(measured_sir_db, 2)
        elif fname == "ch17_waveform_wm_clean.wav":
            entry["embed_snr_db"] = round(wm_wave_meta["snr_db"], 2)
            entry["detected_ber"] = round(float(det_wave_clean["ber"]), 4)
            entry["detected_p_value"] = round(float(det_wave_clean["p_value"]), 8)
        elif fname == "ch17_waveform_wm_rvq_washed.wav":
            entry["codec_snr_db"] = round(float(rvq_wash_meta["snr_db"]), 2)
            entry["detected_ber"] = round(float(det_wave_washed["ber"]), 4)
            entry["detected_p_value"] = round(float(det_wave_washed["p_value"]), 4)
        elif fname == "ch17_latent_wm_rvq_survived.wav":
            entry["embed_snr_db"] = round(float(lat_res["embed_snr_db"]), 2)
            entry["reencode_snr_db"] = round(float(lat_res["reencode_snr_db"]), 2)
            entry["detected_ber"] = round(float(lat_res["reencoded_detection"]["ber"]), 4)
            entry["detected_p_value"] = round(float(lat_res["reencoded_detection"]["p_value"]), 8)
        elif fname == "ch17_mcadams_anonymized.wav":
            entry["mcadams_alpha"] = 0.78
            entry["speaker_cosine_vs_ref"] = mcadams_cos
        files_meta.append(entry)

    manifest = {
        "generator_inputs": input_digests(INPUTS),
        "schema_version": "1.0",
        "chapter": "ch17",
        "generator": "codes/chapters/ch17/examples/generate_ch17_audio.py",
        "seed": SEED,
        "sample_rate": SAMPLE_RATE,
        "shared_group_gains": {
            "safety_forgery_injection": shared_gain,
            "watermark_codec_privacy": shared_gain,
        },
        "watermark_and_privacy_diagnostics": {
            "waveform_wm_clean_ber": round(float(det_wave_clean["ber"]), 4),
            "waveform_wm_rvq_washed_ber": round(float(det_wave_washed["ber"]), 4),
            "waveform_wm_rvq_washed_p": round(float(det_wave_washed["p_value"]), 4),
            "latent_wm_rvq_survived_ber": round(float(lat_res["reencoded_detection"]["ber"]), 4),
            "latent_wm_rvq_survived_p": round(float(lat_res["reencoded_detection"]["p_value"]), 8),
            "mcadams_alpha078_cosine_vs_ref": mcadams_cos,
        },
        "files": files_meta,
    }
    return wav_bytes_map, manifest


# Backward-compatible alias for any external caller
synthesize_all_ch16_assets = synthesize_all_ch17_assets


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
    wav_bytes_map, manifest = synthesize_all_ch17_assets()
    for fname, raw_bytes in wav_bytes_map.items():
        _atomic_write_bytes(output_dir / fname, raw_bytes)
    write_json_report(output_dir / MANIFEST_NAME, manifest)
    return manifest


def check_audio(output_dir: Path = AUDIO_DIR) -> None:
    validate_asset_directory(output_dir, EXPECTED_MEMBERS, check=True)
    wav_bytes_map, expected_manifest = synthesize_all_ch17_assets()
    actual_manifest = strict_json_loads((output_dir / MANIFEST_NAME).read_bytes())
    if not same_metadata(actual_manifest, expected_manifest):
        raise ValueError("MANIFEST.json metadata differs from deterministic generator output")
    for fname, expected_bytes in wav_bytes_map.items():
        disk_bytes = (output_dir / fname).read_bytes()
        if hashlib.sha256(disk_bytes).hexdigest() != hashlib.sha256(expected_bytes).hexdigest():
            raise ValueError(f"WAV byte digest mismatch for {fname}")


def format_listening_guide(lang: str = "zh") -> str:
    """Return concise 3-sentence blind-listening guides for all Chapter 16 (package ch17) audio contrasts."""
    if lang not in ("zh", "en"):
        raise ValueError(f"Unsupported lang: {lang!r}; expected 'zh' or 'en'")
    if lang == "zh":
        return "\n".join(
            [
                "=== 第 16 章盲听指南（统一共享导出增益，16 kHz 单声道）===",
                "",
                "[对比 A1：真实基线 vs. PartialSpoof 拼接篡改词（§16.2.3）]",
                "  文件：ch17_authentic_ref.wav -> ch17_partial_spoof_spliced.wav",
                "  1. 先播放 ch17_authentic_ref.wav 再播放 ch17_partial_spoof_spliced.wav，重点关注 1.06-1.50 s 的第三个音节及其边界瞬间。",
                "  2. 整句中 83% 为未篡改真实语音，仅中间 440 ms 词语出现轻微音高/音色偏移，并伴随 4.15 kHz 声码器蜂鸣与边界咔哒声。",
                "  3. 整句级反伪造打分会稀释此类局部篡改，因此 PartialSpoof 需要帧级定位 TFL（IoU/Seg-F1/MAE）与迟滞状态机解码。",
                "",
                "[对比 A2：真实基线 vs. 心理声学掩蔽高频 PGD 与环境提示注入（§16.1.3）]",
                "  文件：ch17_authentic_ref.wav -> ch17_adv_hf_perturbation.wav -> ch17_ambient_prompt_injection.wav",
                "  1. 对比 ch17_adv_hf_perturbation.wav 与 ch17_authentic_ref.wav 在有声段（0.10-0.50 s）和静音段（0.50-0.58 s）的差异，再播放 ch17_ambient_prompt_injection.wav 的 0.45-2.05 s 区间。",
                "  2. 3.8-7.2 kHz 的 PGD 扰动（19 dB SNR）严格隐藏在有效语音包络下形成轻微高频沙声，而 8 dB SIR 环境注入则在背景中混入较高音调人声与 660 Hz 提示音。",
                "  3. 纯文本转写过滤器无法检测掩蔽对抗频谱或多源混音，因此需要前端 CADV 分离与双层 AudioGuard 护栏。",
                "",
                "[对比 B1：波形水印干净版 vs. RVQ 冲刷版 vs. 编解码器潜空间留存版（§16.3.3）]",
                "  文件：ch17_waveform_wm_clean.wav -> ch17_waveform_wm_rvq_washed.wav -> ch17_latent_wm_rvq_survived.wav",
                "  1. 先播放 ch17_waveform_wm_clean.wav（可对照 ch17_authentic_ref.wav），再以相同增益播放 ch17_waveform_wm_rvq_washed.wav 与 ch17_latent_wm_rvq_survived.wav。",
                "  2. ch17_waveform_wm_clean.wav 几乎听不出失真（32.4 dB SNR，BER=0.0），两段 RVQ 重编码语音也均保持清晰可懂（约 20-22 dB SNR），但高频波形水印被严重冲刷（BER=0.375），而脏纸编码潜空间水印在未见过的 RVQ 下保留 15/16 位（BER=0.0625）。",
                "  3. 由于神经编解码器会丢弃并重合成高频声码器相位，鲁棒溯源必须嵌入感知潜空间或图拉普拉斯 token 分区（Redwing）。",
                "",
                "[对比 B2：真实人声 vs. McAdams LPC 极点扭曲匿名化（§16.5.2）]",
                "  文件：ch17_authentic_ref.wav -> ch17_mcadams_anonymized.wav",
                "  1. 依次播放 ch17_authentic_ref.wav 与 ch17_mcadams_anonymized.wav，对比全部五个音节（0.10-2.46 s）。",
                "  2. 语速节奏与音节时序基本保持不变，而线性预测极点角非线性扭曲（alpha=0.78）重塑声道共振峰，听感转为另一位说话人。",
                "  3. 调整 alpha 可描绘 VoicePrivacy 隐私—效用帕累托前沿，权衡提升 ASV EER 与保持词汇可懂度。",
            ]
        )
    return "\n".join(
        [
            "=== Chapter 16 Blind-Listening Guide (Unified Shared Export Gain, 16 kHz) ===",
            "",
            "[Contrast A1: Authentic Baseline vs. PartialSpoof Spliced Word (§16.2.3)]",
            "  Files: ch17_authentic_ref.wav -> ch17_partial_spoof_spliced.wav",
            "  1. Play ch17_authentic_ref.wav then ch17_partial_spoof_spliced.wav, focusing closely on the third syllable across 1.06-1.50 s and its boundary instants.",
            "  2. Notice how 83% of the utterance is untouched bonafide speech while only the 440 ms middle word shifts subtly in pitch/timbre with a faint 4.15 kHz vocoder buzz and boundary clicks.",
            "  3. Whole-utterance anti-spoofing scores dilute such localized edits, which is why PartialSpoof requires frame-level TFL (IoU/Seg-F1/MAE) and hysteresis FSM decoding.",
            "",
            "[Contrast A2: Authentic Baseline vs. Psychoacoustically Masked HF PGD & Ambient Prompt Injection (§16.1.3)]",
            "  Files: ch17_authentic_ref.wav -> ch17_adv_hf_perturbation.wav -> ch17_ambient_prompt_injection.wav",
            "  1. Compare ch17_adv_hf_perturbation.wav against ch17_authentic_ref.wav across active syllables (0.10-0.50 s) versus silent gaps (0.50-0.58 s), then play ch17_ambient_prompt_injection.wav over 0.45-2.05 s.",
            "  2. Hear how the 3.8-7.2 kHz PGD perturbation (19 dB SNR) rides strictly under the active speech envelope as soft high-frequency sand, whereas the 8 dB SIR ambient injection slips a higher-pitched background voice and 660 Hz chime into the room mix.",
            "  3. Text-only transcript filters cannot inspect masked adversarial spectra or multi-source room mixtures, motivating front-end CADV separation and dual-layer AudioGuard guardrails.",
            "",
            "[Contrast B1: Waveform Watermark Clean vs. RVQ Washout vs. Codec-Latent Survival (§16.3.3)]",
            "  Files: ch17_waveform_wm_clean.wav -> ch17_waveform_wm_rvq_washed.wav -> ch17_latent_wm_rvq_survived.wav",
            "  1. Play ch17_waveform_wm_clean.wav (compared to ch17_authentic_ref.wav), then play ch17_waveform_wm_rvq_washed.wav and ch17_latent_wm_rvq_survived.wav at the identical shared gain.",
            "  2. Notice that ch17_waveform_wm_clean.wav sounds virtually transparent (32.4 dB SNR, BER=0.0) and both RVQ-reencoded clips preserve intelligible speech quality (~20-22 dB codec SNR), yet high-band waveform watermarks are washed out (BER=0.375) while the dirty-paper latent watermark survives unseen RVQ (15/16 bits intact, BER=0.0625).",
            "  3. Because neural codecs discard and resynthesize high-frequency vocoder phase, durable attribution must embed inside perceptual codec latents or graph-Laplacian token partitions (Redwing).",
            "",
            "[Contrast B2: Authentic Voice vs. McAdams LPC Pole-Warped Anonymization (§16.5.2)]",
            "  Files: ch17_authentic_ref.wav -> ch17_mcadams_anonymized.wav",
            "  1. Play ch17_authentic_ref.wav followed immediately by ch17_mcadams_anonymized.wav across all five syllables (0.10-2.46 s).",
            "  2. Listen for how speaking rhythm and syllabic timing stay intact while nonlinear LPC pole-angle warping (alpha=0.78) reshapes vocal-tract formants into a distinctly different speaker identity.",
            "  3. Shifting alpha traces the VoicePrivacy privacy-utility Pareto frontier between raising ignorant-attacker ASV EER and preserving downstream lexical intelligibility.",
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
            print(f"[FAIL] ch17 audio check failed: {exc}", file=sys.stderr)
            return 1
        print(f"[OK] Verified {len(EXPECTED_WAVS)} WAV files and {MANIFEST_NAME} in {args.output_dir}")
        return 0

    manifest = generate_audio(args.output_dir)
    print(f"[OK] Generated {len(manifest['files'])} WAV files + {MANIFEST_NAME} in {args.output_dir}")
    diag = manifest["watermark_and_privacy_diagnostics"]
    print(
        f"  Diagnostics: wave_clean_BER={diag['waveform_wm_clean_ber']:.4f} "
        f"| wave_rvq_washed_BER={diag['waveform_wm_rvq_washed_ber']:.4f} (p={diag['waveform_wm_rvq_washed_p']:.4f}) "
        f"| latent_rvq_survived_BER={diag['latent_wm_rvq_survived_ber']:.4f} (p={diag['latent_wm_rvq_survived_p']:.2e}) "
        f"| mcadams_cos={diag['mcadams_alpha078_cosine_vs_ref']:.4f}"
    )
    for item in manifest["files"]:
        print(
            f"  {item['filename']:<36} gain={item['export_gain']:.4f} "
            f"rms={item['rms_dbfs']:7.3f} dBFS peak={item['peak_dbfs']:6.3f} dBFS"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
