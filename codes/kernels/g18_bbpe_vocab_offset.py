"""G18 (Ch12): Byte-level BPE (BBPE) multimodal vocabulary offset & domain-masked softmax.

Implements:
1. Unified multimodal token ID layout:
   - Text BBPE domain: ``[0, V_txt)``
   - Audio RVQ codebook ``q in [0, Q)``: ``id = V_txt + q * V_a + k``
   - Exact textbook offset anchor: ``151936 + 3 * 2048 + 42 = 158122``
2. Exact invertible global ID encode/decode (scalar and vectorized NumPy).
3. Reversible UTF-8 byte-level BPE encoder/decoder (zero ``<unk>`` on arbitrary
   UTF-8 text including CJK and emoji).
4. Numerically stable domain-masked softmax guaranteeing exact IEEE-754 ``0.0``
   probability outside the active modality/codebook domain.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class VocabLayout:
    """Unified multimodal token ID range layout."""

    v_txt: int = 151936
    num_codebooks: int = 8
    v_audio: int = 2048
    v_special: int = 0

    def __post_init__(self) -> None:
        if self.v_txt < 256:
            raise ValueError("v_txt must be >= 256 for byte-level BPE coverage")
        if self.num_codebooks < 1:
            raise ValueError("num_codebooks must be >= 1")
        if self.v_audio < 1:
            raise ValueError("v_audio must be >= 1")
        if self.v_special < 0:
            raise ValueError("v_special must be >= 0")

    @property
    def audio_start(self) -> int:
        return self.v_txt

    @property
    def audio_end(self) -> int:
        return self.v_txt + self.num_codebooks * self.v_audio

    @property
    def total_vocab_size(self) -> int:
        return self.audio_end + self.v_special

    def codebook_range(self, q: int) -> tuple[int, int]:
        if not (0 <= q < self.num_codebooks):
            raise ValueError(f"Codebook index q={q} out of [0, {self.num_codebooks})")
        start = self.v_txt + q * self.v_audio
        return start, start + self.v_audio


def encode_audio_token(
    q: int,
    k: int,
    *,
    v_txt: int = 151936,
    v_audio: int = 2048,
    num_codebooks: int = 8,
) -> int:
    """Encode ``(codebook q, code k)`` to global multimodal ID ``V_txt + q * V_a + k``."""
    if not (0 <= q < num_codebooks):
        raise ValueError(f"q={q} out of [0, {num_codebooks})")
    if not (0 <= k < v_audio):
        raise ValueError(f"k={k} out of [0, {v_audio})")
    return int(v_txt + q * v_audio + k)


def encode_audio_tokens(
    q: np.ndarray,
    k: np.ndarray,
    *,
    v_txt: int = 151936,
    v_audio: int = 2048,
    num_codebooks: int = 8,
) -> np.ndarray:
    """Vectorized audio token encoding ``V_txt + q * V_a + k``."""
    q_arr = np.asarray(q, dtype=np.int64)
    k_arr = np.asarray(k, dtype=np.int64)
    if q_arr.shape != k_arr.shape:
        raise ValueError("q and k must have identical shapes")
    if np.any((q_arr < 0) | (q_arr >= num_codebooks)):
        raise ValueError(f"q values out of [0, {num_codebooks})")
    if np.any((k_arr < 0) | (k_arr >= v_audio)):
        raise ValueError(f"k values out of [0, {v_audio})")
    return v_txt + q_arr * v_audio + k_arr


def decode_global_token(
    global_id: int,
    *,
    v_txt: int = 151936,
    v_audio: int = 2048,
    num_codebooks: int = 8,
    v_special: int = 0,
) -> tuple[str, int, int]:
    """Invert global token ID back to ``(domain, codebook_or_minus1, local_id)``."""
    gid = int(global_id)
    audio_end = v_txt + num_codebooks * v_audio
    total = audio_end + v_special
    if gid < 0 or gid >= total:
        raise ValueError(f"global_id={gid} out of [0, {total})")
    if gid < v_txt:
        return ("text", -1, gid)
    if gid < audio_end:
        rel = gid - v_txt
        q, k = divmod(rel, v_audio)
        return ("audio", int(q), int(k))
    return ("special", -1, gid - audio_end)


def decode_global_tokens(
    global_ids: np.ndarray,
    *,
    v_txt: int = 151936,
    v_audio: int = 2048,
    num_codebooks: int = 8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized global token decoding for text + audio unified vocabulary.

    Returns ``(is_audio, q, local_id)`` where ``q == -1`` for text tokens.
    """
    gids = np.asarray(global_ids, dtype=np.int64)
    audio_end = v_txt + num_codebooks * v_audio
    if np.any((gids < 0) | (gids >= audio_end)):
        raise ValueError(f"global_ids out of [0, {audio_end})")
    is_audio = gids >= v_txt
    rel = np.where(is_audio, gids - v_txt, 0)
    q = np.where(is_audio, rel // v_audio, -1)
    local_id = np.where(is_audio, rel % v_audio, gids)
    return is_audio, q, local_id


def bbpe_byte_encode(
    text: str,
    merges: Sequence[tuple[int, int]] = (),
) -> list[int]:
    """Reversible byte-level BPE encoding (base bytes 0..255 + ordered pair merges).

    Because every UTF-8 byte maps to ``0..255``, any Unicode string encodes with
    zero ``<unk>`` tokens and decodes losslessly via :func:`bbpe_byte_decode`.
    """
    ids = list(text.encode("utf-8"))
    for merge_idx, (a, b) in enumerate(merges):
        new_id = 256 + merge_idx
        out: list[int] = []
        i = 0
        n = len(ids)
        while i < n:
            if i + 1 < n and ids[i] == a and ids[i + 1] == b:
                out.append(new_id)
                i += 2
            else:
                out.append(ids[i])
                i += 1
        ids = out
    return ids


def bbpe_byte_decode(
    token_ids: Sequence[int],
    merges: Sequence[tuple[int, int]] = (),
) -> str:
    """Exact inverse of :func:`bbpe_byte_encode`."""
    vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
    for merge_idx, (a, b) in enumerate(merges):
        vocab[256 + merge_idx] = vocab[a] + vocab[b]
    raw = b"".join(vocab[int(tid)] for tid in token_ids)
    return raw.decode("utf-8")


def domain_masked_softmax(
    logits: np.ndarray,
    active_domain: str | tuple[int, int],
    *,
    v_txt: int = 151936,
    v_audio: int = 2048,
    num_codebooks: int = 8,
    active_codebook: int | None = None,
) -> np.ndarray:
    """Compute domain-masked softmax with exact ``0.0`` probability outside active span.

    Args:
        logits: Array of shape ``(..., V)``.
        active_domain: Either ``"text"``, ``"audio"`` (all audio codebooks or a
            single codebook if ``active_codebook`` is given), or an explicit
            ``(start, end)`` half-open index tuple.
        v_txt, v_audio, num_codebooks: Vocabulary geometry used when
            ``active_domain`` is ``"text"`` or ``"audio"``.
        active_codebook: Optional codebook index ``q`` when ``active_domain=="audio"``.

    Returns:
        Probability array of the same shape as ``logits``, where every inactive
        entry is exact IEEE-754 ``0.0`` and active entries sum to ``1.0``.
    """
    arr = np.asarray(logits, dtype=np.float64)
    if arr.ndim < 1:
        raise ValueError("logits must have at least 1 dimension")
    if not np.all(np.isfinite(arr)):
        raise ValueError("logits must contain finite values")
    vocab_size = arr.shape[-1]

    if isinstance(active_domain, tuple):
        start, end = int(active_domain[0]), int(active_domain[1])
    elif active_domain == "text":
        start, end = 0, int(v_txt)
    elif active_domain == "audio":
        if active_codebook is None:
            start, end = int(v_txt), int(v_txt + num_codebooks * v_audio)
        else:
            if not (0 <= active_codebook < num_codebooks):
                raise ValueError(f"active_codebook={active_codebook} out of range")
            start = int(v_txt + active_codebook * v_audio)
            end = start + int(v_audio)
    else:
        raise ValueError(f"Unsupported active_domain: {active_domain!r}")

    if not (0 <= start < end <= vocab_size):
        raise ValueError(
            f"Active span [{start}, {end}) invalid for logits vocab_size={vocab_size}"
        )

    probs = np.zeros_like(arr, dtype=np.float64)
    active_slice = arr[..., start:end]
    shifted = active_slice - np.max(active_slice, axis=-1, keepdims=True)
    exp_active = np.exp(shifted)
    probs[..., start:end] = exp_active / np.sum(exp_active, axis=-1, keepdims=True)
    return probs


def run_demo() -> dict[str, object]:
    """Run deterministic G18 teaching demo verifying offset, BBPE & domain mask."""
    layout = VocabLayout(v_txt=151936, num_codebooks=8, v_audio=2048)

    # 1. Exact textbook offset verification: 151936 + 3 * 2048 + 42 = 158122
    anchor_id = encode_audio_token(
        q=3, k=42, v_txt=layout.v_txt, v_audio=layout.v_audio, num_codebooks=layout.num_codebooks
    )
    anchor_decoded = decode_global_token(
        anchor_id, v_txt=layout.v_txt, v_audio=layout.v_audio, num_codebooks=layout.num_codebooks
    )

    # 2. Reversible BBPE byte encoding on multilingual UTF-8 text (CJK + ASCII)
    sample_text = "语音Omni-3.5"
    merges = [(ord("O"), ord("m")), (ord("n"), ord("i"))]
    bbpe_ids = bbpe_byte_encode(sample_text, merges=merges)
    bbpe_roundtrip = bbpe_byte_decode(bbpe_ids, merges=merges)

    # 3. Domain-masked softmax on a compact layout (fast < 1 ms) verifying exact 0.0
    rng = np.random.default_rng(18)
    mini_v_txt, mini_q, mini_v_a = 512, 4, 64
    mini_vocab = mini_v_txt + mini_q * mini_v_a
    logits = rng.normal(loc=0.0, scale=4.0, size=(3, mini_vocab))
    # Inject huge competing logits in the inactive domains to prove strict zeroing
    logits[:, :mini_v_txt] += 50.0
    probs_cb2 = domain_masked_softmax(
        logits,
        "audio",
        v_txt=mini_v_txt,
        v_audio=mini_v_a,
        num_codebooks=mini_q,
        active_codebook=2,
    )
    s2 = mini_v_txt + 2 * mini_v_a
    e2 = s2 + mini_v_a
    inactive_mask = np.ones(mini_vocab, dtype=bool)
    inactive_mask[s2:e2] = False
    max_inactive_prob = float(np.max(probs_cb2[:, inactive_mask]))
    active_prob_sum = float(np.mean(np.sum(probs_cb2[:, s2:e2], axis=-1)))

    return {
        "kernel_id": "G18",
        "total_vocab_size": layout.total_vocab_size,
        "anchor_global_id": anchor_id,
        "anchor_decoded": anchor_decoded,
        "bbpe_token_count": len(bbpe_ids),
        "bbpe_exact_roundtrip": bbpe_roundtrip == sample_text,
        "masked_softmax_max_inactive_prob": max_inactive_prob,
        "masked_softmax_active_sum": active_prob_sum,
    }


if __name__ == "__main__":
    print(run_demo())
