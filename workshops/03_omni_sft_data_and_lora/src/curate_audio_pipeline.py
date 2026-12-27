"""Workshop 3: Real-WAV audio curation, PCM16 clipping, SNR, acoustic MinHash & 4-layer license gate.

Reads real WAV files directly from the resolved audio directory, computes true
PCM16 clipping ratios and frame-based SNR, extracts deterministic discrete
acoustic token sequences for 16x8 BLAKE2b-64 MinHash LSH deduplication and
eval-leak blocking, and audits four-layer transitive licenses.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import tempfile
from typing import Any, Sequence

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from workshops.conftest import list_speech_wavs, read_wav_raw_int16

# Auditable demo consent register; load a signed compliance register in production.
REVIEWED_LICENSE_REGISTER: dict[str, dict[str, str]] = {
    "pd-librivox-001": {
        "code": "MIT",
        "teacher_weights": "Apache-2.0",
        "raw_audio_split": "Public-Domain-Mark-1.0",
    },
    "demo-consent-001": {
        "code": "Apache-2.0",
        "teacher_weights": "Apache-2.0",
        "raw_audio_split": "CC-BY-4.0",
    },
}

FORBIDDEN_LICENSES = {"CC-BY-NC-4.0", "CC-BY-NC-SA-4.0", "GPL-3.0", "GPL-3.0-only", "AGPL-3.0"}


def inspect_wav_quality(wav_path: Path) -> dict[str, Any]:
    """Measure true PCM16 clipping count, duration, and frame-based SNR from a real WAV."""
    pcm, sr = read_wav_raw_int16(wav_path)
    if pcm.ndim == 2:
        pcm = pcm[:, 0]
    sample_count = int(len(pcm))
    # PCM16 full-scale saturation: -32768 or +32767 before any gain scaling
    clipped_count = int(np.sum((pcm <= -32768) | (pcm >= 32767)))
    duration_s = sample_count / float(sr)

    x = pcm.astype(np.float64) / 32768.0
    hop = max(1, int(0.02 * sr))
    n_frames = len(x) // hop
    frames = x[: n_frames * hop].reshape(n_frames, hop)
    frame_power = np.mean(frames * frames, axis=1) + 1e-12
    # Estimate speech vs floor power via p90 / p10 energy ratio
    p_signal = float(np.percentile(frame_power, 90))
    p_noise = float(np.percentile(frame_power, 10))
    snr_db = float(10.0 * np.log10(max(p_signal, 1e-12) / max(p_noise, 1e-12)))

    # Deterministic discrete acoustic tokens (40 ms frames quantized across 8 subbands)
    acoustic_tokens = extract_acoustic_tokens(x, sr)
    return {
        "clip_id": wav_path.stem,
        "wav_path": str(wav_path),
        "sample_rate": sr,
        "sample_count": sample_count,
        "clipped_count": clipped_count,
        "clip_ratio": round(clipped_count / float(max(1, sample_count)), 6),
        "duration_s": round(duration_s, 3),
        "snr_db": round(snr_db, 2),
        "acoustic_tokens": acoustic_tokens,
    }


def extract_acoustic_tokens(signal: np.ndarray, sample_rate: int, frame_ms: float = 40.0) -> list[int]:
    """Extract deterministic integer acoustic tokens from 40 ms log-band energy profiles."""
    frame_len = max(64, int(round(frame_ms * sample_rate / 1000.0)))
    n_frames = len(signal) // frame_len
    if n_frames < 4:
        padded = np.pad(signal, (0, max(0, 4 * frame_len - len(signal))))
        n_frames = 4
    else:
        padded = signal[: n_frames * frame_len]

    frames = padded.reshape(n_frames, frame_len)
    win = np.hanning(frame_len)
    spec = np.abs(np.fft.rfft(frames * win[None, :], axis=1)) + 1e-9
    log_spec = np.log(spec)
    # Pool into 6 coarse frequency bands and derive a 10-bit deterministic perceptual code per frame
    bands = np.array_split(log_spec, 6, axis=1)
    band_means = np.stack([b.mean(axis=1) for b in bands], axis=1)
    # Normalize per clip to be invariant to playback gain
    norm = (band_means - band_means.mean(axis=0, keepdims=True)) / (
        band_means.std(axis=0, keepdims=True) + 1e-6
    )
    tokens: list[int] = []
    for row in norm:
        # Quantize sign & coarse magnitude of first 5 band deltas into a compact token ID
        bits = 0
        for idx in range(5):
            bits = (bits << 2) | int(np.clip(np.floor((row[idx] + 2.0) * 1.0), 0, 3))
        tokens.append(int(bits))
    return tokens


def grams(tokens: Sequence[int]) -> frozenset[tuple[int, ...]]:
    if len(tokens) < 4:
        raise ValueError("Expected at least four acoustic tokens")
    return frozenset(tuple(tokens[i : i + 4]) for i in range(len(tokens) - 3))


def clip_ok(rec: dict[str, Any]) -> bool:
    n, clipped = rec.get("sample_count"), rec.get("clipped_count")
    return (
        type(n) is int
        and type(clipped) is int
        and n > 0
        and 0 <= clipped <= n
        and 1000 * clipped < n
    )


def exact_jaccard_ge_three_quarters(a: frozenset[tuple[int, ...]], b: frozenset[tuple[int, ...]]) -> bool:
    return 4 * len(a & b) >= 3 * len(a | b)


def minhash_sig(tokens: Sequence[int], num_perm: int = 128, ngram: int = 4) -> np.ndarray:
    shingles = {tuple(tokens[i : i + ngram]) for i in range(max(1, len(tokens) - ngram + 1))}
    sig = np.full(num_perm, np.iinfo(np.uint64).max, dtype=np.uint64)
    mask64 = (1 << 64) - 1
    for shingle in shingles:
        raw = ",".join(map(str, shingle)).encode("utf-8")
        h0 = int.from_bytes(hashlib.blake2b(raw, digest_size=8).digest(), "little")
        for perm_idx in range(num_perm):
            mixed = (h0 * (6364136223846793005 + 2 * perm_idx) + 1442695040888963407) & mask64
            val = np.uint64(mixed)
            if val < sig[perm_idx]:
                sig[perm_idx] = val
    return sig


def lsh_keys(sig: np.ndarray, bands: int = 16, rows: int = 8) -> list[tuple[int, bytes]]:
    return [
        (band, sig[band * rows : (band + 1) * rows].astype("<u8").tobytes())
        for band in range(bands)
    ]


def build_lsh_index(sequences: Sequence[Sequence[int]]) -> dict[tuple[int, bytes], set[frozenset[tuple[int, ...]]]]:
    index: dict[tuple[int, bytes], set[frozenset[tuple[int, ...]]]] = {}
    for tokens in sequences:
        group = grams(tokens)
        for key in lsh_keys(minhash_sig(tokens)):
            index.setdefault(key, set()).add(group)
    return index


def confirmed_near_duplicate(
    keys: Sequence[tuple[int, bytes]],
    group: frozenset[tuple[int, ...]],
    index: dict[tuple[int, bytes], set[frozenset[tuple[int, ...]]]],
) -> bool:
    return any(
        exact_jaccard_ge_three_quarters(group, other)
        for key in keys
        for other in index.get(key, ())
    )


def recall_probe(reference: Sequence[int], probes: Sequence[Sequence[int]]) -> dict[str, Any]:
    """Measure LSH false-negative misses against exact Jaccard >= 0.75."""
    index = build_lsh_index([reference])
    actual = 0
    missed: list[int] = []
    ref_g = grams(reference)
    for pos, tokens in enumerate(probes):
        g = grams(tokens)
        if exact_jaccard_ge_three_quarters(ref_g, g):
            actual += 1
            if not confirmed_near_duplicate(lsh_keys(minhash_sig(tokens)), g, index):
                missed.append(pos)
    return {"actual": actual, "missed": missed}


def license_violations(
    layers: object,
    register: dict[str, dict[str, str]] | None = None,
) -> list[str]:
    """Four-layer license audit against reviewed register and commercial-safe denylist."""
    reg = REVIEWED_LICENSE_REGISTER if register is None else register
    if not isinstance(layers, dict):
        return ["license_layers"]
    proof = layers.get("consent_proof")
    if not isinstance(proof, str) or proof not in reg:
        return ["consent_proof"]
    expected = reg[proof]
    bad: list[str] = []
    for key, val in expected.items():
        actual = layers.get(key)
        if actual != val or actual in FORBIDDEN_LICENSES:
            bad.append(f"{key}={actual}")
    extra = layers.keys() - expected.keys() - {"consent_proof"}
    if extra:
        bad.append(f"unexpected_fields={sorted(extra)}")
    return bad


def curate_manifest(
    records: Sequence[dict[str, Any]],
    eval_index: dict[tuple[int, bytes], set[frozenset[tuple[int, ...]]]],
    out_jsonl: Path,
    *,
    limit: int = 500,
    min_snr_db: float = 15.0,
) -> dict[str, int]:
    """Filter candidate audio records through quality, license, eval-leak, and dedup gates."""
    seen_index: dict[tuple[int, bytes], set[frozenset[tuple[int, ...]]]] = {}
    kept_lines: list[str] = []
    stats = {"kept": 0, "quality": 0, "license": 0, "eval_leak": 0, "dup": 0}

    for rec in records:
        if len(kept_lines) >= limit:
            break
        quality_ok = (
            3.0 <= float(rec["duration_s"]) <= 30.0
            and float(rec["snr_db"]) >= min_snr_db
            and clip_ok(rec)
        )
        if not quality_ok:
            stats["quality"] += 1
            continue
        if license_violations(rec.get("license_layers")):
            stats["license"] += 1
            continue
        keys = lsh_keys(minhash_sig(rec["acoustic_tokens"]))
        group = grams(rec["acoustic_tokens"])
        if confirmed_near_duplicate(keys, group, eval_index):
            stats["eval_leak"] += 1
            continue
        if confirmed_near_duplicate(keys, group, seen_index):
            stats["dup"] += 1
            continue
        for key in keys:
            seen_index.setdefault(key, set()).add(group)
        kept_lines.append(
            json.dumps(
                {
                    "messages": [
                        {"role": "user", "content": "<audio>Transcribe and summarize intent."},
                        {"role": "assistant", "content": rec["transcript"]},
                    ],
                    "audios": [rec["wav_path"]],
                    "meta": {
                        "clip_id": rec["clip_id"],
                        "lang": rec["lang"],
                        "snr_db": rec["snr_db"],
                        "clip_ratio": rec["clip_ratio"],
                        "license_layers": rec["license_layers"],
                    },
                },
                ensure_ascii=False,
            )
        )
        stats["kept"] += 1

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    out_jsonl.write_text("\n".join(kept_lines) + ("\n" if kept_lines else ""), encoding="utf-8")
    return stats


def run_real_directory_curation(out_jsonl: Path) -> dict[str, Any]:
    """Inspect real speech WAVs from the repository + injected negative probes."""
    wavs = list_speech_wavs()
    clean_lic = {
        "code": "MIT",
        "teacher_weights": "Apache-2.0",
        "raw_audio_split": "Public-Domain-Mark-1.0",
        "consent_proof": "pd-librivox-001",
    }
    inspected = [inspect_wav_quality(p) for p in wavs]
    # Reserve the final real speech WAV as a held-out eval anchor to verify eval-leak blocking
    eval_anchor = inspected[-1]
    eval_index = build_lsh_index([eval_anchor["acoustic_tokens"]])

    records: list[dict[str, Any]] = []
    for item in inspected[:-1]:
        lang = "zh" if item["clip_id"].startswith("zh_") else "en"
        records.append(
            {
                **item,
                "lang": lang,
                "license_layers": clean_lic,
                "transcript": f"[{lang}] Verified real speech clip {item['clip_id']}.",
            }
        )

    # Inject 4 deterministic negative control probes derived from real clips:
    # 1) Exact eval-set leak; 2) Near-duplicate of first real clip; 3) NC license taint; 4) Severe clipping
    records.append(
        {
            **eval_anchor,
            "clip_id": "injected_eval_leak",
            "lang": "zh",
            "license_layers": clean_lic,
            "transcript": "Held-out eval leak probe.",
        }
    )
    records.append(
        {
            **inspected[0],
            "clip_id": "injected_near_dup",
            "lang": "en",
            "license_layers": clean_lic,
            "transcript": "Duplicate probe.",
        }
    )
    records.append(
        {
            **inspected[1],
            "clip_id": "injected_nc_taint",
            "lang": "en",
            "license_layers": dict(clean_lic, raw_audio_split="CC-BY-NC-4.0"),
            "transcript": "Non-commercial taint probe.",
        }
    )
    records.append(
        {
            **inspected[2],
            "clip_id": "injected_clipped",
            "lang": "en",
            "clipped_count": max(100, inspected[2]["sample_count"] // 50),
            "license_layers": clean_lic,
            "transcript": "Clipped PCM16 probe.",
        }
    )

    stats = curate_manifest(records, eval_index, out_jsonl, limit=500, min_snr_db=10.0)
    a = [12, 45, 7, 99, 3, 18, 42, 7, 55, 11]
    probe = recall_probe(a, [a[:-1] + [88], a[:-1] + [101]])
    return {
        "real_wavs_scanned": len(wavs),
        "eval_anchor": eval_anchor["clip_id"],
        "curation_stats": stats,
        "recall_probe": probe,
        "out_jsonl": str(out_jsonl),
        "jsonl_lines": len(out_jsonl.read_text(encoding="utf-8").splitlines()),
    }


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        res = run_real_directory_curation(Path(tmp) / "curated.jsonl")
        print(json.dumps(res, indent=2, ensure_ascii=False))
