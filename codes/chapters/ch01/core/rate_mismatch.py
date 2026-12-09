"""Chapter 1 pure-NumPy numerical core: rate mismatch, context scaling, RTF, V2V, and DPI.

Pedagogical Map (Ch 01, ``chapters/01_problem-definition.md``):
- §1.1 (Eq. 1-1): Five-category modality & duplex boundary classifier
  (ALM, SLM, SDM, OLM, Voice Agent).
- §1.2 (Eq. 1-2..1-7): Modality rate ladder (24 kHz PCM -> 4 tok/s text),
  multi-stream sequence expansion (flattened / delay / parallel), codec bitrate
  & PCM compression ratio, quadratic O(N^2) attention FLOPs, and KV-cache VRAM.
- §1.3 (Eq. 1-8): Six architectural paradigms (A–F) I/O & token-rate budgets.
- §1.4 (Eq. 1-9..1-14): Hop-normalized RTF/RTFx & window-length trap, streaming
  lookahead TTFA, V2V stage waterfall, Data-Processing Inequality (DPI) irony
  bottleneck toy, and Voice Tax reasoning gap.

Epistemic Layers:
- Most routines are ``[Exact Algorithm]`` (closed-form arithmetic/information
  identities).
- ``dpi_prosody_bottleneck_loss`` is ``[Mechanistic Toy]`` (exact Shannon MI on
  a 4-state binary XOR prosody-irony generative channel).
- ``paradigm_af_budget`` is ``[Stylized Model]`` (exact step arithmetic paired
  with representative literature TTFA envelopes).
"""
from __future__ import annotations

import math
from typing import Mapping, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Strict Pre-Cast Validation Helpers (reject complex / bool / non-finite early)
# ---------------------------------------------------------------------------

def _is_bool_scalar(val: object) -> bool:
    return isinstance(val, (bool, np.bool_))


def _as_finite_real_float(
    val: object,
    name: str,
    *,
    strictly_positive: bool = False,
    non_negative: bool = False,
) -> float:
    """Validate scalar is a real finite number BEFORE casting to float64."""
    if _is_bool_scalar(val):
        raise ValueError(f"{name} must be a real number, not bool")
    if isinstance(val, (complex, np.complexfloating)):
        raise ValueError(f"{name} must be a real number, not complex")
    if isinstance(val, np.ndarray):
        if val.ndim != 0:
            raise ValueError(f"{name} must be a scalar")
        if np.issubdtype(val.dtype, np.bool_) or np.iscomplexobj(val):
            raise ValueError(f"{name} must be a real number")
        val = val.item()
        if _is_bool_scalar(val) or isinstance(val, (complex, np.complexfloating)):
            raise ValueError(f"{name} must be a real number")
    try:
        out = float(val)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite real number") from exc
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite")
    if strictly_positive and out <= 0.0:
        raise ValueError(f"{name} must be strictly positive")
    if non_negative and out < 0.0:
        raise ValueError(f"{name} must be non-negative")
    return out


def _as_positive_int(val: object, name: str, *, min_value: int = 1) -> int:
    """Validate an integer parameter strictly (rejecting bool, float, complex)."""
    if _is_bool_scalar(val) or isinstance(val, (complex, np.complexfloating, float, np.floating)):
        raise ValueError(f"{name} must be an integer >= {min_value}")
    if isinstance(val, np.ndarray):
        if val.ndim != 0 or not np.issubdtype(val.dtype, np.integer):
            raise ValueError(f"{name} must be a scalar integer >= {min_value}")
        val = val.item()
    if not isinstance(val, (int, np.integer)):
        raise ValueError(f"{name} must be an integer >= {min_value}")
    iv = int(val)
    if iv < min_value:
        raise ValueError(f"{name} must be >= {min_value}")
    return iv


def _as_finite_real_array(
    arr: object,
    name: str,
    *,
    ndim: int | None = None,
    non_negative: bool = False,
    strictly_positive: bool = False,
) -> np.ndarray:
    """Validate array has no bool/complex/non-finite entries BEFORE float64 cast."""
    raw = np.asarray(arr)
    if raw.size == 0:
        raise ValueError(f"{name} must be non-empty")
    if np.issubdtype(raw.dtype, np.bool_):
        raise ValueError(f"{name} must contain real numbers, not bool")
    if np.iscomplexobj(raw):
        raise ValueError(f"{name} must contain real numbers, not complex")
    if raw.dtype == object:
        for elem in raw.flat:
            if _is_bool_scalar(elem) or isinstance(elem, (complex, np.complexfloating)):
                raise ValueError(f"{name} must contain real numbers, not bool or complex")
    try:
        x = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be convertible to finite real float64") from exc
    if not np.all(np.isfinite(x)):
        raise ValueError(f"{name} must contain only finite real numbers")
    if ndim is not None and x.ndim != ndim:
        raise ValueError(f"{name} must have ndim={ndim}, got {x.ndim}")
    if strictly_positive and np.any(x <= 0.0):
        raise ValueError(f"{name} entries must be strictly positive")
    if non_negative and np.any(x < 0.0):
        raise ValueError(f"{name} entries must be non-negative")
    return x


# ---------------------------------------------------------------------------
# 1.1 Five-Category Model Taxonomy Boundary Classifier
# ---------------------------------------------------------------------------

def classify_model_boundary(
    input_modalities: Sequence[str],
    output_modalities: Sequence[str],
    *,
    duplex_level: str = "none",
    has_external_tools: bool = False,
) -> str:
    """[Exact Algorithm] Classify a system into {Voice Agent, OLM, SDM, SLM, ALM} (Ch 01 §1.1.1, Eq. 1-1).

    Allowed modality symbols:
      "T" (text), "S" (human speech), "A" (general audio: speech+music+env),
      "I" (image), "V" (video).
    Allowed duplex_level:
      "none" (offline/batch), "half" (turn-based streaming),
      "L0", "L1", "L2", "L3" (full-duplex hierarchy, Lu et al. 2026).
    """
    if type(has_external_tools) is not bool:
        raise ValueError("has_external_tools must be bool")
    valid_mods = {"T", "S", "A", "I", "V"}
    in_set = set(input_modalities)
    out_set = set(output_modalities)
    if not in_set or not in_set.issubset(valid_mods):
        raise ValueError(f"input_modalities must be non-empty subset of {sorted(valid_mods)}")
    if not out_set or not out_set.issubset(valid_mods):
        raise ValueError(f"output_modalities must be non-empty subset of {sorted(valid_mods)}")
    valid_duplex = {"none", "half", "L0", "L1", "L2", "L3"}
    if duplex_level not in valid_duplex:
        raise ValueError(f"duplex_level must be in {sorted(valid_duplex)}")

    has_speech_io = bool({"S", "A"} & in_set) and bool({"S", "A"} & out_set)
    if has_external_tools and has_speech_io:
        return "Voice Agent"

    has_vision = bool({"I", "V"} & (in_set | out_set))
    has_audio = bool({"S", "A"} & (in_set | out_set))
    if has_vision and has_audio and len(in_set) >= 3 and len(out_set) >= 2:
        return "OLM"

    if has_speech_io and duplex_level in {"L0", "L1", "L2", "L3"}:
        return f"SDM (Full-Duplex {duplex_level})"
    if has_speech_io and duplex_level == "half":
        return "SDM (Half-Duplex)"

    if "A" in in_set or "A" in out_set:
        return "ALM"
    if "S" in in_set or "S" in out_set:
        return "SLM"
    if has_vision:
        return "VLM" if "T" in (in_set | out_set) else "Vision Model"
    return "Text LLM"


# ---------------------------------------------------------------------------
# 1.2 Rate Mismatch Ladder, Multi-Stream Expansion, Bitrate & Context Scaling
# ---------------------------------------------------------------------------

CANONICAL_RATE_SPECS: tuple[dict, ...] = (
    {
        "id": "pcm_24k",
        "label": "24 kHz 16-bit PCM",
        "frame_rate_hz": 24000.0,
        "n_codebooks": 1,
        "vocab_sizes": (65536,),
        "kind": "waveform",
    },
    {
        "id": "mel_100hz",
        "label": "100 Hz Log-Mel (10 ms hop)",
        "frame_rate_hz": 100.0,
        "n_codebooks": 1,
        "vocab_sizes": None,
        "kind": "continuous_frame",
    },
    {
        "id": "ssl_50hz",
        "label": "50 Hz SSL (HuBERT / Whisper)",
        "frame_rate_hz": 50.0,
        "n_codebooks": 1,
        "vocab_sizes": None,
        "kind": "continuous_frame",
    },
    {
        "id": "encodec_75hz_q8",
        "label": "75 Hz x 8 EnCodec (24 kHz)",
        "frame_rate_hz": 75.0,
        "n_codebooks": 8,
        "vocab_sizes": (1024,) * 8,
        "kind": "discrete_codec",
    },
    {
        "id": "mimi_12p5hz_q8",
        "label": "12.5 Hz x 8 Mimi (Split-RVQ)",
        "frame_rate_hz": 12.5,
        "n_codebooks": 8,
        "vocab_sizes": (2048,) * 8,
        "kind": "discrete_codec",
    },
    {
        "id": "glm4voice_12p5hz_q1",
        "label": "12.5 Hz x 1 GLM-4-Voice",
        "frame_rate_hz": 12.5,
        "n_codebooks": 1,
        "vocab_sizes": (16384,),
        "kind": "discrete_codec",
    },
    {
        "id": "speech_text_4tps",
        "label": "Natural Spoken Text (~4 tok/s)",
        "frame_rate_hz": 4.0,
        "n_codebooks": 1,
        "vocab_sizes": None,
        "kind": "text",
    },
)


def codec_bitrate_bps(frame_rate_hz: float, vocab_sizes: Sequence[int] | np.ndarray) -> float:
    """[Exact Algorithm] Discrete audio bitrate ``R = f_r * sum_q log2(V_q)`` in bps (Ch 01 §1.2.2, Eq. 1-4)."""
    fr = _as_finite_real_float(frame_rate_hz, "frame_rate_hz", strictly_positive=True)
    vs = _as_finite_real_array(vocab_sizes, "vocab_sizes", ndim=1, strictly_positive=True)  # (Q,)
    if np.any(vs <= 1.0):
        raise ValueError("each codebook size V_q must be > 1")
    # Decimal SI bits/s (1 kbps = 1000 bps) per telecom/codec convention.
    bits_per_frame = float(np.sum(np.log2(vs)))
    return float(fr * bits_per_frame)


def compression_ratio_vs_pcm(
    bitrate_bps: float,
    *,
    sample_rate_hz: float = 24000.0,
    bits_per_sample: int = 16,
) -> float:
    """[Exact Algorithm] Compression ratio ``(f_s * B_bit) / R`` vs raw PCM (Ch 01 §1.2.2, Eq. 1-5)."""
    r = _as_finite_real_float(bitrate_bps, "bitrate_bps", strictly_positive=True)
    fs = _as_finite_real_float(sample_rate_hz, "sample_rate_hz", strictly_positive=True)
    bits = _as_positive_int(bits_per_sample, "bits_per_sample", min_value=1)
    return float((fs * bits) / r)


def multistream_sequence_length(
    duration_s: float,
    frame_rate_hz: float,
    n_codebooks: int = 1,
    *,
    layout: str = "flattened",
) -> int:
    """[Exact Algorithm] Multi-stream sequence step count (Ch 01 §1.2.1, Eq. 1-2 & 1-3).

    Layouts:
      - ``"flattened"``: ``T_aud * Q`` (1D raster flattening, Eq. 1-2)
      - ``"delay"``: ``T_aud + Q - 1`` (MusicGen diagonal delay steps, Eq. 1-3)
      - ``"parallel"``: ``T_aud`` (single temporal step with Q parallel heads/depth, Eq. 1-3)
    """
    dur = _as_finite_real_float(duration_s, "duration_s", non_negative=True)
    fr = _as_finite_real_float(frame_rate_hz, "frame_rate_hz", strictly_positive=True)
    q = _as_positive_int(n_codebooks, "n_codebooks", min_value=1)
    # +1e-12 guards exact IEEE products like 600.0 * 12.5 against 7499.999999999999 truncation.
    t_aud = int(math.floor(dur * fr + 1e-12))
    if layout == "flattened":
        return t_aud * q
    if layout == "delay":
        return (t_aud + q - 1) if t_aud > 0 else 0
    if layout == "parallel":
        return t_aud
    raise ValueError("layout must be one of {'flattened', 'delay', 'parallel'}")


def compute_rate_ladder(
    duration_s: float,
    *,
    text_rate_tps: float = 4.0,
    specs: Sequence[Mapping] | None = None,
) -> list[dict]:
    """[Exact Algorithm] Modality rate mismatch ladder from 24 kHz PCM to text (Ch 01 §1.2.1, Eq. 1-2..1-4)."""
    dur = _as_finite_real_float(duration_s, "duration_s", strictly_positive=True)
    txt_rate = _as_finite_real_float(text_rate_tps, "text_rate_tps", strictly_positive=True)
    text_tokens = multistream_sequence_length(dur, txt_rate, 1, layout="parallel")
    if text_tokens < 1:
        raise ValueError("duration_s * text_rate_tps must be >= 1 so reference text_tokens >= 1")
    items = CANONICAL_RATE_SPECS if specs is None else specs
    rows: list[dict] = []
    for spec in items:
        fr = _as_finite_real_float(spec["frame_rate_hz"], "frame_rate_hz", strictly_positive=True)
        q = _as_positive_int(spec.get("n_codebooks", 1), "n_codebooks", min_value=1)
        t_aud = multistream_sequence_length(dur, fr, q, layout="parallel")
        n_flat = multistream_sequence_length(dur, fr, q, layout="flattened")
        n_delay = multistream_sequence_length(dur, fr, q, layout="delay")
        vs = spec.get("vocab_sizes")
        bps = codec_bitrate_bps(fr, vs) if vs is not None else None
        rows.append({
            "id": str(spec["id"]),
            "label": str(spec["label"]),
            "frame_rate_hz": fr,
            "n_codebooks": q,
            "temporal_steps": t_aud,
            "flattened_units": n_flat,
            "delay_steps": n_delay,
            "ratio_temporal_vs_text": t_aud / text_tokens,
            "ratio_flattened_vs_text": n_flat / text_tokens,
            "attn_pairs_ratio_temporal": (t_aud / text_tokens) ** 2,
            "attn_pairs_ratio_flattened": (n_flat / text_tokens) ** 2,
            "bitrate_bps": bps,
        })
    return rows


def expansion_table_over_durations(
    frame_rate_hz: float,
    n_codebooks: int,
    durations_s: Sequence[float] = (60.0, 600.0, 3600.0),
    *,
    context_limit: int = 131072,
) -> list[dict]:
    """[Exact Algorithm] Multi-duration sequence expansion vs context window (Ch 01 §1.2.2, Eq. 1-2 & 1-3)."""
    fr = _as_finite_real_float(frame_rate_hz, "frame_rate_hz", strictly_positive=True)
    q = _as_positive_int(n_codebooks, "n_codebooks", min_value=1)
    ctx = _as_positive_int(context_limit, "context_limit", min_value=1)
    durs = _as_finite_real_array(durations_s, "durations_s", ndim=1, strictly_positive=True)
    rows: list[dict] = []
    for d in durs:
        dur = float(d)
        t_aud = multistream_sequence_length(dur, fr, q, layout="parallel")
        n_flat = multistream_sequence_length(dur, fr, q, layout="flattened")
        n_delay = multistream_sequence_length(dur, fr, q, layout="delay")
        rows.append({
            "duration_s": dur,
            "t_aud": t_aud,
            "flattened_tokens": n_flat,
            "delay_steps": n_delay,
            "flattened_exceeds_ctx": n_flat > ctx,
            "temporal_exceeds_ctx": t_aud > ctx,
        })
    return rows


def max_duration_for_context_s(
    context_window_tokens: int,
    frame_rate_hz: float,
    n_codebooks: int = 1,
    *,
    layout: str = "flattened",
) -> float:
    """[Exact Algorithm] Max continuous audio duration fitting in ``context_window_tokens`` (Ch 01 §1.2.2, Eq. 1-2 & 1-3)."""
    ctx = _as_positive_int(context_window_tokens, "context_window_tokens", min_value=1)
    fr = _as_finite_real_float(frame_rate_hz, "frame_rate_hz", strictly_positive=True)
    q = _as_positive_int(n_codebooks, "n_codebooks", min_value=1)
    if layout == "flattened":
        return float(ctx / (fr * q))
    if layout == "delay":
        usable = max(0, ctx - (q - 1))
        return float(usable / fr)
    if layout == "parallel":
        return float(ctx / fr)
    raise ValueError("layout must be one of {'flattened', 'delay', 'parallel'}")


def attention_flops_vs_rate(
    duration_s: float,
    rates_hz: Sequence[float] | np.ndarray,
    *,
    d_model: int = 4096,
    ref_rate_hz: float = 4.0,
) -> list[dict]:
    """[Exact Algorithm] Quadratic self-attention pairs ``N^2`` & FLOPs ``4 N^2 d`` (Ch 01 §1.2.3, Eq. 1-6)."""
    dur = _as_finite_real_float(duration_s, "duration_s", strictly_positive=True)
    rates = _as_finite_real_array(rates_hz, "rates_hz", ndim=1, strictly_positive=True)  # (M,)
    d_m = _as_positive_int(d_model, "d_model", min_value=1)
    ref = _as_finite_real_float(ref_rate_hz, "ref_rate_hz", strictly_positive=True)
    n_ref = dur * ref
    rows: list[dict] = []
    for r in rates:
        rate = float(r)
        n_tok = dur * rate
        pairs = n_tok * n_tok
        # 2*N^2*d for QK^T plus 2*N^2*d for Attn*V (1 MAC = 2 FLOPs) -> 4*N^2*d per layer.
        flops = 4.0 * pairs * d_m
        rows.append({
            "rate_hz": rate,
            "seq_len": int(math.floor(n_tok + 1e-12)),
            "attn_pairs": float(pairs),
            "per_layer_attn_gflops": float(flops / 1e9),
            "quadratic_ratio_vs_ref": float((n_tok / n_ref) ** 2),
        })
    return rows


def context_kv_scaling_mib(
    duration_s: float,
    token_rate_hz: float,
    *,
    n_layers: int = 32,
    n_kv_heads: int = 8,
    head_dim: int = 128,
    batch_size: int = 1,
    bytes_per_elem: int = 2,
    vram_budget_gib: float = 24.0,
) -> dict:
    """[Exact Algorithm] Binary MiB/GiB KV-cache footprint ``2 L B H_kv N d_h b`` (Ch 01 §1.2.3, Eq. 1-7)."""
    dur = _as_finite_real_float(duration_s, "duration_s", strictly_positive=True)
    rate = _as_finite_real_float(token_rate_hz, "token_rate_hz", strictly_positive=True)
    layers = _as_positive_int(n_layers, "n_layers", min_value=1)
    kv_h = _as_positive_int(n_kv_heads, "n_kv_heads", min_value=1)
    d_h = _as_positive_int(head_dim, "head_dim", min_value=1)
    bsz = _as_positive_int(batch_size, "batch_size", min_value=1)
    bpe = _as_positive_int(bytes_per_elem, "bytes_per_elem", min_value=1)
    budget_gib = _as_finite_real_float(vram_budget_gib, "vram_budget_gib", strictly_positive=True)

    seq_len = int(math.floor(dur * rate + 1e-12))
    # Factor 2 stores both K and V tensors; binary 1024^2 / 1024^3 match GPU VRAM units (MiB/GiB).
    bytes_per_tok = 2 * layers * bsz * kv_h * d_h * bpe
    total_bytes = bytes_per_tok * seq_len
    kib_per_tok = bytes_per_tok / 1024.0
    total_mib = total_bytes / (1024.0 ** 2)
    total_gib = total_bytes / (1024.0 ** 3)
    max_tokens_in_budget = (budget_gib * (1024.0 ** 3)) / bytes_per_tok
    max_minutes_in_budget = (max_tokens_in_budget / rate) / 60.0
    return {
        "seq_len": seq_len,
        "bytes_per_token": bytes_per_tok,
        "kib_per_token": kib_per_tok,
        "total_bytes": total_bytes,
        "total_mib": total_mib,
        "total_gib": total_gib,
        "max_minutes_for_budget": max_minutes_in_budget,
    }


# ---------------------------------------------------------------------------
# 1.3 Six Paradigms Quantitative Budget
# ---------------------------------------------------------------------------

def paradigm_af_budget(duration_s: float = 600.0) -> list[dict]:
    """[Stylized Model] Paradigms A–F token-step arithmetic & literature TTFA envelopes (Ch 01 §1.3.2, Eq. 1-8).

    Input step counts are exact for canonical rates; TTFA ranges reflect stylized
    system envelopes reported across representative 2024–2026 deployments.
    """
    dur = _as_finite_real_float(duration_s, "duration_s", strictly_positive=True)
    specs = (
        ("A", "Cascaded (ASR->LLM->TTS)", 4.0, 4.0, (700.0, 1500.0), "L0 external VAD"),
        ("B", "Audio Encoder + Adapter -> LLM", 12.5, 4.0, None, "Offline / text-out"),
        ("C", "Single-Stream / Interleaved Discrete AR", 12.5, 12.5, (300.0, 800.0), "Half / time-sliced L2"),
        ("D", "Multi-Stream / Time-Depth (Moshi-class)", 12.5, 12.5, (160.0, 250.0), "Native L2 full-duplex"),
        ("E", "Decoupled Thinker-Talker (Qwen3-Omni-class)", 12.5, 12.5, (210.0, 250.0), "L1 or L2 TDM duplex"),
        ("F", "Continuous-Latent / Discrete Diffusion", 12.5, 12.5, (150.0, 1000.0), "Chunked / offline NAR"),
    )
    rows: list[dict] = []
    for code, name, in_hz, out_hz, ttfa_range, duplex in specs:
        rows.append({
            "paradigm": code,
            "name": name,
            "llm_input_rate_hz": in_hz,
            "llm_output_step_hz": out_hz,
            "input_steps_for_duration": int(math.floor(dur * in_hz + 1e-12)),
            "ttfa_range_ms": ttfa_range,
            "duplex_support": duplex,
        })
    return rows


# ---------------------------------------------------------------------------
# 1.4 Real-Time Metrics (Hop-Normalized RTF / RTFx, TTFA, V2V) & Voice Tax
# ---------------------------------------------------------------------------

def compute_rtf(proc_time_ms: float, hop_duration_ms: float) -> float:
    """[Exact Algorithm] Hop-normalized Real-Time Factor ``T_proc / T_hop`` (Ch 01 §1.4.1, Eq. 1-9)."""
    t_proc = _as_finite_real_float(proc_time_ms, "proc_time_ms", non_negative=True)
    t_hop = _as_finite_real_float(hop_duration_ms, "hop_duration_ms", strictly_positive=True)
    return float(t_proc / t_hop)


def compute_rtfx(proc_time_ms: float, hop_duration_ms: float) -> float:
    """[Exact Algorithm] Inverse Real-Time Factor ``T_hop / T_proc`` (Ch 01 §1.4.1, Eq. 1-9)."""
    t_proc = _as_finite_real_float(proc_time_ms, "proc_time_ms", strictly_positive=True)
    t_hop = _as_finite_real_float(hop_duration_ms, "hop_duration_ms", strictly_positive=True)
    return float(t_hop / t_proc)


def window_vs_hop_rtf_trap(
    proc_time_ms: float,
    hop_duration_ms: float,
    window_duration_ms: float,
    *,
    stream_duration_s: float = 60.0,
) -> dict:
    """[Exact Algorithm] Quantify normalizing RTF by analysis window vs hop stride (Ch 01 §1.4.1, Eq. 1-9 & 1-10)."""
    t_proc = _as_finite_real_float(proc_time_ms, "proc_time_ms", strictly_positive=True)
    t_hop = _as_finite_real_float(hop_duration_ms, "hop_duration_ms", strictly_positive=True)
    t_win = _as_finite_real_float(window_duration_ms, "window_duration_ms", strictly_positive=True)
    dur = _as_finite_real_float(stream_duration_s, "stream_duration_s", non_negative=True)
    if t_win < t_hop:
        raise ValueError("window_duration_ms must be >= hop_duration_ms")

    # Why hop_duration_ms is the true denominator: a new chunk arrives every T_hop ms regardless
    # of overlap, so dividing by T_win underestimates load by T_win / T_hop and masks queue blowup.
    true_rtf = t_proc / t_hop
    fake_rtf = t_proc / t_win
    backlog_rate = max(0.0, true_rtf - 1.0)
    return {
        "true_rtf": float(true_rtf),
        "true_rtfx": float(1.0 / true_rtf),
        "fake_window_rtf": float(fake_rtf),
        "fake_window_rtfx": float(1.0 / fake_rtf),
        "underestimation_factor": float(t_win / t_hop),
        "is_realtime_true": bool(true_rtf <= 1.0),
        "is_realtime_fake": bool(fake_rtf <= 1.0),
        "backlog_rate_s_per_s": float(backlog_rate),
        "backlog_after_stream_s": float(backlog_rate * dur),
    }


def streaming_ttfa_ms(
    hop_ms: float,
    lookahead_frames: int,
    compute_ms: float,
    *,
    net_ms: float = 0.0,
) -> dict:
    """[Exact Algorithm] Streaming algorithmic latency & TTFA budget (Ch 01 §1.4.1, Eq. 1-11)."""
    hop = _as_finite_real_float(hop_ms, "hop_ms", strictly_positive=True)
    look = _as_positive_int(lookahead_frames, "lookahead_frames", min_value=0)
    comp = _as_finite_real_float(compute_ms, "compute_ms", non_negative=True)
    net = _as_finite_real_float(net_ms, "net_ms", non_negative=True)
    # 1 base hop to buffer the first frame + lookahead_frames future hops before emission.
    alg_ms = (1 + look) * hop
    total = alg_ms + comp + net
    return {
        "hop_ms": hop,
        "lookahead_frames": look,
        "lookahead_ms": float(look * hop),
        "algorithmic_latency_ms": float(alg_ms),
        "total_ttfa_ms": float(total),
        "strictly_causal": bool(look == 0),
    }


def v2v_latency_sum(
    stage_latencies_ms: Mapping[str, float] | Sequence[float] | np.ndarray,
    *,
    human_gap_ms: float = 200.0,
) -> dict:
    """[Exact Algorithm] Serial sum of V2V pipeline stage latencies (Ch 01 §1.4.2, Eq. 1-12)."""
    human = _as_finite_real_float(human_gap_ms, "human_gap_ms", strictly_positive=True)
    if isinstance(stage_latencies_ms, Mapping):
        if not stage_latencies_ms:
            raise ValueError("stage_latencies_ms must be non-empty")
        names = list(stage_latencies_ms.keys())
        vals = np.array(
            [_as_finite_real_float(stage_latencies_ms[k], f"stage[{k}]", non_negative=True) for k in names],
            dtype=np.float64,
        )
    else:
        vals = _as_finite_real_array(stage_latencies_ms, "stage_latencies_ms", ndim=1, non_negative=True)
        names = [f"stage_{i}" for i in range(vals.size)]

    total = float(np.sum(vals))
    shares = {
        name: (float(v / total) if total > 0.0 else 0.0)
        for name, v in zip(names, vals)
    }
    dom_idx = int(np.argmax(vals))
    return {
        "total_ms": total,
        "shares": shares,
        "dominant_stage": names[dom_idx],
        "dominant_ms": float(vals[dom_idx]),
        "excess_over_human_ms": float(total - human),
        "ratio_to_human": float(total / human),
    }


def compare_cascaded_vs_native_v2v(
    cascaded_stages_ms: Mapping[str, float] | Sequence[float],
    native_stages_ms: Mapping[str, float] | Sequence[float],
    *,
    human_gap_ms: float = 200.0,
) -> dict:
    """[Exact Algorithm] Compare cascaded vs native full-duplex V2V latency (Ch 01 §1.4.2, Eq. 1-12)."""
    casc = v2v_latency_sum(cascaded_stages_ms, human_gap_ms=human_gap_ms)
    nat = v2v_latency_sum(native_stages_ms, human_gap_ms=human_gap_ms)
    if nat["total_ms"] <= 0.0:
        raise ValueError("native total latency must be strictly positive")
    return {
        "cascaded_total_ms": casc["total_ms"],
        "native_total_ms": nat["total_ms"],
        "saved_ms": float(casc["total_ms"] - nat["total_ms"]),
        "speedup_ratio": float(casc["total_ms"] / nat["total_ms"]),
        "cascaded_excess_over_human_ms": casc["excess_over_human_ms"],
        "native_excess_over_human_ms": nat["excess_over_human_ms"],
        "cascaded_dominant_stage": casc["dominant_stage"],
        "native_dominant_stage": nat["dominant_stage"],
    }


# ---------------------------------------------------------------------------
# Data-Processing Inequality Toy Mutual-Information Loss & Voice Tax
# ---------------------------------------------------------------------------

def discrete_entropy_bits(probs: Sequence[float] | np.ndarray) -> float:
    """[Exact Algorithm] Shannon entropy ``H(P) = -sum_{p>0} p log2(p)`` in bits (Ch 01 §1.4.3, Eq. 1-13)."""
    p = _as_finite_real_array(probs, "probs", non_negative=True)  # (K,)
    total = float(np.sum(p))
    if not math.isclose(total, 1.0, rel_tol=1e-7, abs_tol=1e-7):
        raise ValueError(f"probs must sum to 1, got {total}")
    nz = p[p > 0.0]  # Exclude exact zeros so 0 * log2(0) evaluates cleanly to 0.
    return float(-np.sum(nz * np.log2(nz)))


def mutual_information_bits(joint_probs: np.ndarray | Sequence[Sequence[float]]) -> dict:
    """[Exact Algorithm] Exact discrete mutual information ``I(X; Y)`` in bits (Ch 01 §1.4.3, Eq. 1-13)."""
    pxy = _as_finite_real_array(joint_probs, "joint_probs", ndim=2, non_negative=True)  # (|X|, |Y|)
    total = float(np.sum(pxy))
    if not math.isclose(total, 1.0, rel_tol=1e-7, abs_tol=1e-7):
        raise ValueError(f"joint_probs must sum to 1, got {total}")
    px = np.sum(pxy, axis=1)  # (|X|,)
    py = np.sum(pxy, axis=0)  # (|Y|,)
    hx = discrete_entropy_bits(px)
    hy = discrete_entropy_bits(py)
    hxy = discrete_entropy_bits(pxy.ravel())
    # Clamp -1e-16 floating-point roundoff on independent product distributions to 0.0.
    mi = max(0.0, hx + hy - hxy)
    h_y_given_x = max(0.0, hxy - hx)
    return {
        "H_X_bits": hx,
        "H_Y_bits": hy,
        "H_XY_bits": hxy,
        "H_Y_given_X_bits": h_y_given_x,
        "I_XY_bits": float(mi),
    }


def dpi_prosody_bottleneck_loss(
    p_irony: float = 0.25,
    *,
    acoustic_error: float = 0.0,
    asr_error: float = 0.0,
) -> dict:
    """[Mechanistic Toy] Data-Processing Inequality prosody-to-text bottleneck (Ch 01 §1.4.3, Eq. 1-13).

    Generative model:
      - Literal lexical polarity W ~ Bernoulli(0.5).
      - Independent prosodic irony flag S ~ Bernoulli(p_irony).
      - True speaker intent Y = W XOR S  (so H(Y) = 1.0 bit).
      - Full audio observation X = (W, A), where A flips S with prob acoustic_error.
      - Cascaded ASR transcript W_hat flips W with prob asr_error and drops A.
    Because Y -> X -> W_hat forms a Markov chain (P(W_hat | Y, X) = P(W_hat | W)),
    the Data-Processing Inequality guarantees I(Y; W_hat) <= I(Y; X).
    """
    p = _as_finite_real_float(p_irony, "p_irony", non_negative=True)
    eps_a = _as_finite_real_float(acoustic_error, "acoustic_error", non_negative=True)
    eps_w = _as_finite_real_float(asr_error, "asr_error", non_negative=True)
    if p > 1.0:
        raise ValueError("p_irony must be in [0, 1]")
    if eps_a > 0.5:
        raise ValueError("acoustic_error must be in [0, 0.5]")
    if eps_w > 0.5:
        raise ValueError("asr_error must be in [0, 0.5]")

    # Joint P(X=(w,a), Y=y) of shape (4, 2)
    joint_xy = np.zeros((4, 2), dtype=np.float64)
    for w in (0, 1):
        for s in (0, 1):
            y = w ^ s
            p_ws = 0.5 * (p if s == 1 else (1.0 - p))
            for a in (0, 1):
                p_a_given_s = (1.0 - eps_a) if a == s else eps_a
                joint_xy[2 * w + a, y] += p_ws * p_a_given_s

    # Joint P(W_hat, Y) of shape (2, 2)
    joint_wy = np.zeros((2, 2), dtype=np.float64)
    for w in (0, 1):
        for s in (0, 1):
            y = w ^ s
            p_ws = 0.5 * (p if s == 1 else (1.0 - p))
            for w_hat in (0, 1):
                p_what_given_w = (1.0 - eps_w) if w_hat == w else eps_w
                joint_wy[w_hat, y] += p_ws * p_what_given_w

    mi_audio = mutual_information_bits(joint_xy)
    mi_text = mutual_information_bits(joint_wy)
    i_aud = mi_audio["I_XY_bits"]
    i_txt = mi_text["I_XY_bits"]
    loss_bits = max(0.0, i_aud - i_txt)
    loss_frac = (loss_bits / i_aud) if i_aud > 0.0 else 0.0

    # Bayes-optimal intent accuracy given X vs given W_hat
    acc_audio = float(np.sum(np.max(joint_xy, axis=1)))
    acc_text = float(np.sum(np.max(joint_wy, axis=1)))

    return {
        "H_Y_bits": mi_audio["H_Y_bits"],
        "I_Y_audio_bits": i_aud,
        "I_Y_text_bits": i_txt,
        "mi_loss_bits": float(loss_bits),
        "mi_loss_fraction": float(loss_frac),
        "dpi_holds": bool(i_txt <= i_aud + 1e-12),
        "bayes_acc_audio": acc_audio,
        "bayes_acc_text": acc_text,
    }


def voice_tax_gap(text_score_pct: float, voice_score_pct: float) -> dict:
    """[Exact Algorithm] Quantify Voice Tax gap in pp and relative ratio (Ch 01 §1.4.4, Eq. 1-14)."""
    t_s = _as_finite_real_float(text_score_pct, "text_score_pct", non_negative=True)
    v_s = _as_finite_real_float(voice_score_pct, "voice_score_pct", non_negative=True)
    if t_s > 100.0 or v_s > 100.0:
        raise ValueError("scores must be percentages in [0, 100]")
    abs_drop = t_s - v_s
    retention = (v_s / t_s) if t_s > 0.0 else 0.0
    rel_tax = (abs_drop / t_s) if t_s > 0.0 else 0.0
    return {
        "text_score_pct": t_s,
        "voice_score_pct": v_s,
        "abs_drop_pp": float(abs_drop),
        "retention_ratio": float(retention),
        "relative_tax_pct": float(rel_tax * 100.0),
    }
