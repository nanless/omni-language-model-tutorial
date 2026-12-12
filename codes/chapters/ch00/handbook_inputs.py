"""HB-01 input adapters. Optional Torch packages load only when requested."""
from pathlib import Path
import os


def resolve_audio(path=None, *, root=None):
    """Resolve an absolute WAV override, or a path relative to the tutorial."""
    base = Path(root) if root else Path(__file__).resolve().parents[3]
    audio = Path(path or os.environ.get("OMNI_WAV") or "codes/chapters/ch00/audio/ch00_pcm_16bit.wav")
    resolved = (base / audio.expanduser()).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    return str(resolved)


def load_mono_audio(path, target_sr):
    audio = resolve_audio(path)
    import torch
    import torchaudio

    wave, rate = torchaudio.load(audio)
    if wave.shape[0] > 1:
        wave = wave.mean(dim=0, keepdim=True)
    if rate != target_sr:
        wave = torchaudio.functional.resample(wave, orig_freq=rate, new_freq=target_sr)
    return wave.to(torch.float32).clamp(-1.0, 1.0).unsqueeze(0)


def pad_s3_mels(rows):
    """Illustrate S3's axis contract with NumPy, keeping original frame lengths."""
    import numpy as np

    if not rows or any(x.ndim != 2 or x.shape[1] != 128 or not len(x) for x in rows):
        raise ValueError("Expected nonempty time-major Mel arrays (T, 128)")
    lengths = np.array([len(x) for x in rows], dtype=np.int64)
    padded = np.zeros((len(rows), 128, lengths.max()), dtype=rows[0].dtype)
    for i, x in enumerate(rows):
        padded[i, :, :len(x)] = x.T
    return padded, lengths


def qwen_rows_to_bqt(rows):
    """One singleton batch per unpadded Qwen 12Hz encoder result."""
    if not isinstance(rows, (list, tuple)) or not rows:
        raise ValueError("Expected one valid-length code matrix per utterance")
    out = []
    for row in rows:
        if row.ndim != 2 or row.shape[1] != 16 or not row.shape[0]:
            raise ValueError("Expected (T, 16)")
        if int(row.min()) < 0 or int(row.max()) >= 2048:
            raise ValueError("Qwen code out of range")
        out.append(row.transpose(0, 1).unsqueeze(0).contiguous())
    return out
