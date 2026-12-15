"""Chapter 13 pure-NumPy core: Roofline arithmetic intensity, dual-stream KV cache
binary VRAM accounting (MiB/GiB), HBM concurrency ceilings, sliding-window KV eviction
with RoPE suffix shift invariance, VoxServe SM spatial-partitioning throughput model,
and streaming latency/RTF/speculative-decoding calculators.

Textbook anchors: Chapter 13 (§13.1.2–§13.1.4, §13.2.2–§13.2.3, §13.5.1),
Equations (13-1)–(13-8) and (13-22)–(13-23).

Epistemic scope:
  - [Exact Algorithm]: Roofline ridge & GEMM arithmetic intensity (Eq. 13-1, 13-2),
    HBM concurrency ceiling (Eq. 13-3), dual-stream Thinker–Talker binary VRAM budget
    (Eq. 13-4), hop-normalized RTF/TTFA & speculative codec speedup (Eq. 13-5, 13-6),
    inter-stage hidden-state IPC bandwidth (Eq. 13-7), sliding-window KV hysteresis
    eviction & exact RoPE suffix position shift invariance (Eq. 13-23).
  - [Stylized Model]: Single-GPU 132-SM spatial partitioning & 3-lane SLO throughput
    model (`voxserve_sm_partition_eval`, Eq. 13-8) calibrated with sub-linear SM scaling
    exponents (0.55 memory-bound LM / 0.82 compute-bound codec).

All memory capacities strictly follow IEC binary units (1 MiB = 2**20 B, 1 GiB = 2**30 B)
per global notation N7, while network/codec bitrates use decimal units (bps/kbps).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
import numpy as np

from codes.chapters.ch00.core.math_foundations import kv_cache_bytes, rope_1d

MIB = 1024.0 ** 2
GIB = 1024.0 ** 3

# Verified hardware envelope constants (dense FP16/BF16 with FP32 accumulate TFLOPS; HBM/UMA BW in TB/s).
# Sources: NVIDIA Ada GPU Architecture Whitepaper Appendix A (RTX 4090 dense FP16 w/ FP32 acc = 165.2 TFLOPS,
# dense FP8 = 330.3 TFLOPS); Apple M4 Max 40-core GPU (~32.4 TFLOPS FP16, no native hardware FP8).
HARDWARE_SPECS: dict[str, dict[str, float | None]] = {
    "H100_SXM": {"peak_fp16_tflops": 989.0, "peak_fp8_tflops": 1979.0, "hbm_bw_tb_s": 3.35, "vram_gib": 80.0, "sms": 132.0},
    "A100_80G": {"peak_fp16_tflops": 312.0, "peak_fp8_tflops": 312.0, "hbm_bw_tb_s": 2.04, "vram_gib": 80.0, "sms": 108.0},
    "RTX_4090": {"peak_fp16_tflops": 165.2, "peak_fp8_tflops": 330.3, "hbm_bw_tb_s": 1.008, "vram_gib": 24.0, "sms": 128.0},
    "M4_MAX": {"peak_fp16_tflops": 32.4, "peak_fp8_tflops": None, "hbm_bw_tb_s": 0.546, "vram_gib": 64.0, "sms": 40.0},
}


# ---------------------------------------------------------------------------
# 1. Prefill / Decode Roofline & HBM Bandwidth Concurrency Ceiling
# ---------------------------------------------------------------------------

def roofline_ridge_point(peak_tflops: float, hbm_bw_tb_s: float) -> float:
    """[Exact Algorithm] Compute hardware Roofline ridge intensity I* = Peak_FLOP/s / BW_B/s (Ch. 13 §13.1.2, Eq. 13-1)."""
    if peak_tflops <= 0.0 or hbm_bw_tb_s <= 0.0:
        raise ValueError("peak_tflops and hbm_bw_tb_s must be strictly positive")
    return peak_tflops / hbm_bw_tb_s


def linear_prefill_decode_roofline(
    batch_size: int,
    tokens_per_step: int,
    d_in: int,
    d_out: int,
    *,
    bytes_per_weight: float = 2.0,
    bytes_per_act: float = 2.0,
    peak_tflops: float = 989.0,
    hbm_bw_tb_s: float = 3.35,
) -> dict[str, float | str]:
    """[Exact Algorithm] Exact GEMM Roofline arithmetic intensity for Y = X W^T (Ch. 13 §13.1.2, Eq. 13-1–13-2).

    Why streaming decode hits the HBM wall: for B=1 decode (`M=1`), intensity I ~ 2/b_w = 1 FLOP/B
    against H100's 295 FLOP/B FP16 ridge, leaving >99.6% of Tensor Cores idle waiting on HBM reads.
    X has shape (M, d_in) where M = batch_size * tokens_per_step, W has shape (d_out, d_in).
    FLOPs = 2 * M * d_in * d_out.
    Bytes moved = bytes_per_weight * d_in * d_out + bytes_per_act * M * (d_in + d_out).
    """
    if min(batch_size, tokens_per_step, d_in, d_out) < 1:
        raise ValueError("dimensions and batch/tokens must be >= 1")
    if bytes_per_weight <= 0.0 or bytes_per_act <= 0.0:
        raise ValueError("byte widths must be positive")
    m = float(batch_size * tokens_per_step)
    flops = 2.0 * m * float(d_in) * float(d_out)
    weight_bytes = bytes_per_weight * float(d_in) * float(d_out)
    act_bytes = bytes_per_act * m * float(d_in + d_out)
    total_bytes = weight_bytes + act_bytes
    intensity = flops / total_bytes
    ridge = roofline_ridge_point(peak_tflops, hbm_bw_tb_s)
    attainable_tflops = min(peak_tflops, intensity * hbm_bw_tb_s)
    regime = "compute_bound" if intensity >= ridge else "memory_bound"
    # Ideal Roofline execution time in microseconds: flops / (attainable_tflops * 1e12) * 1e6
    time_us = flops / (attainable_tflops * 1e6)
    return {
        "m_tokens": m,
        "flops": flops,
        "total_bytes": total_bytes,
        "arithmetic_intensity_flop_per_byte": intensity,
        "ridge_intensity_flop_per_byte": ridge,
        "attainable_tflops": attainable_tflops,
        "utilization_pct": 100.0 * attainable_tflops / peak_tflops,
        "regime": regime,
        "step_time_us": time_us,
    }


def hbm_concurrency_ceiling(
    active_params_b: float,
    bytes_per_weight: float,
    kv_bytes_per_token_all_layers: int,
    context_tokens: int,
    *,
    hbm_bw_tb_s: float = 3.35,
    token_rate_hz: float = 12.5,
    bw_efficiency: float = 0.75,
) -> dict[str, float]:
    """[Exact Algorithm] Real-time streaming concurrency ceiling under HBM memory-bandwidth wall (Ch. 13 §13.1.2, Eq. 13-3).

    In synchronous batched decode of C concurrent streams advancing at `token_rate_hz`:
    Each step loads active model weights once (W_bytes) plus C streams' KV caches (C * S * kv_tok).
    Per-step wall time under memory-bound Roofline:
        t_step(C) = (W_bytes + C * KV_stream_bytes) / (BW_eff).
    Real-time condition requires t_step(C) <= 1 / token_rate_hz:
        W_bytes + C * KV_stream_bytes <= BW_eff / token_rate_hz
        => C_max = floor((BW_eff / token_rate_hz - W_bytes) / KV_stream_bytes).
    Also reports per-step weight-only floor latency (C=1) and single-step bytes/sec.
    """
    if active_params_b <= 0.0 or bytes_per_weight <= 0.0 or token_rate_hz <= 0.0:
        raise ValueError("active_params_b, bytes_per_weight, and token_rate_hz must be positive")
    if kv_bytes_per_token_all_layers <= 0 or context_tokens < 1:
        raise ValueError("kv_bytes_per_token_all_layers and context_tokens must be >= 1")
    if not (0.0 < bw_efficiency <= 1.0):
        raise ValueError("bw_efficiency must lie in (0, 1]")

    eff_bw_bytes_s = hbm_bw_tb_s * 1e12 * bw_efficiency
    weight_bytes = active_params_b * 1e9 * bytes_per_weight
    kv_stream_bytes = float(kv_bytes_per_token_all_layers * context_tokens)
    budget_bytes_per_frame = eff_bw_bytes_s / token_rate_hz

    t_weight_ms = 1000.0 * weight_bytes / eff_bw_bytes_s
    t_c1_ms = 1000.0 * (weight_bytes + kv_stream_bytes) / eff_bw_bytes_s
    hop_ms = 1000.0 / token_rate_hz
    if budget_bytes_per_frame <= weight_bytes:
        max_streams = 0.0
    else:
        max_streams = math.floor((budget_bytes_per_frame - weight_bytes) / kv_stream_bytes)
    return {
        "weight_gib": weight_bytes / GIB,
        "kv_per_stream_mib": kv_stream_bytes / MIB,
        "frame_budget_ms": hop_ms,
        "weight_read_ms": t_weight_ms,
        "c1_step_ms": t_c1_ms,
        "c1_rtf": t_c1_ms / hop_ms,
        "max_realtime_streams": float(max_streams),
        "effective_bw_gb_s": eff_bw_bytes_s / 1e9,
    }


# ---------------------------------------------------------------------------
# 2. Dual-Stream Thinker + Talker Heterogeneous VRAM Budget (Binary MiB/GiB)
# ---------------------------------------------------------------------------

def dual_stream_vram_budget(
    *,
    thinker_params_b: float,
    thinker_bytes_per_param: float,
    talker_params_b: float,
    talker_bytes_per_param: float,
    encoder_params_b: float,
    encoder_bytes_per_param: float,
    vocoder_params_b: float,
    vocoder_bytes_per_param: float,
    thinker_layers: int,
    thinker_kv_heads: int,
    thinker_head_dim: int,
    thinker_seq_len: int,
    talker_layers: int,
    talker_kv_heads: int,
    talker_head_dim: int,
    talker_seq_len: int,
    batch_size: int = 1,
    kv_bytes_per_elem: int = 2,
    enc_act_mib: float = 512.0,
    voc_buf_mib: float = 512.0,
    overhead_mib: float = 1536.0,
) -> dict[str, float]:
    """[Exact Algorithm] Binary MiB / GiB memory budget for a Thinker-Talker Omni LM (Ch. 13 §13.1.3, Eq. 13-4).

    Uses ch00.kv_cache_bytes so all KV calculations stay bit-exact with Chapter 0.
    """
    w_thinker = thinker_params_b * 1e9 * thinker_bytes_per_param
    w_talker = talker_params_b * 1e9 * talker_bytes_per_param
    w_encoder = encoder_params_b * 1e9 * encoder_bytes_per_param
    w_vocoder = vocoder_params_b * 1e9 * vocoder_bytes_per_param
    w_total = w_thinker + w_talker + w_encoder + w_vocoder

    kv_think_b = kv_cache_bytes(
        thinker_layers, thinker_kv_heads, thinker_head_dim,
        thinker_seq_len, batch_size=batch_size, bytes_per_elem=kv_bytes_per_elem,
    )
    kv_talk_b = kv_cache_bytes(
        talker_layers, talker_kv_heads, talker_head_dim,
        talker_seq_len, batch_size=batch_size, bytes_per_elem=kv_bytes_per_elem,
    )
    runtime_b = (enc_act_mib + voc_buf_mib + overhead_mib) * MIB
    total_b = w_total + kv_think_b + kv_talk_b + runtime_b

    return {
        "weights_thinker_mib": w_thinker / MIB,
        "weights_talker_mib": w_talker / MIB,
        "weights_encoder_mib": w_encoder / MIB,
        "weights_vocoder_mib": w_vocoder / MIB,
        "weights_total_gib": w_total / GIB,
        "kv_thinker_mib": kv_think_b / MIB,
        "kv_talker_mib": kv_talk_b / MIB,
        "kv_total_gib": (kv_think_b + kv_talk_b) / GIB,
        "runtime_buffers_gib": runtime_b / GIB,
        "total_mib": total_b / MIB,
        "total_gib": total_b / GIB,
        "vocoder_weight_share_pct": 100.0 * w_vocoder / max(w_total, 1.0),
    }


def audio_context_token_budget(
    duration_minutes: float,
    audio_hz: float,
    *,
    full_duplex: bool = False,
    text_tok_per_min: float = 210.0,
    video_fps: float = 0.0,
    tokens_per_video_frame: int = 64,
) -> dict[str, float]:
    """[Exact Algorithm] Compute total multimodal token count for a conversation of given length (Ch. 13 §13.1.3)."""
    if duration_minutes < 0.0 or audio_hz < 0.0 or video_fps < 0.0:
        raise ValueError("duration and rates must be non-negative")
    secs = duration_minutes * 60.0
    audio_tracks = 2 if full_duplex else 1
    audio_tok = secs * audio_hz * audio_tracks
    text_tok = duration_minutes * text_tok_per_min
    video_tok = secs * video_fps * tokens_per_video_frame
    total = audio_tok + text_tok + video_tok
    return {
        "audio_tokens": audio_tok,
        "text_tokens": text_tok,
        "video_tokens": video_tok,
        "total_tokens": total,
        "audio_share_pct": 100.0 * audio_tok / max(total, 1e-12),
    }


# ---------------------------------------------------------------------------
# 3. Streaming Latency, Hop-Normalized RTF, TTFB vs TTFA, ASG Speculation
# ---------------------------------------------------------------------------

def streaming_metrics_summary(
    compute_times_ms: list[float] | np.ndarray,
    hop_duration_ms: float,
    *,
    header_byte_ms: float,
    first_pcm_ms: float,
    jitter_buffer_ms: float = 0.0,
) -> dict[str, float]:
    """[Exact Algorithm] Hop-normalized RTF, RTFx, TTFB vs. TTFA gap, ICL, jitter, and playback stalls (Ch. 13 §13.1.4, Eq. 13-5).

    Per Red Line #3 and N7, streaming RTF is normalized strictly by new hop duration
    (not overlapped window length). Why mean RTF < 1 still stalls: a single compute spike
    exceeding `hop_duration_ms` drains an empty buffer unless absorbed by `jitter_buffer_ms`.
    """
    ct = np.asarray(compute_times_ms, dtype=np.float64)  # (N_chunks,)
    if ct.ndim != 1 or ct.size < 2:
        raise ValueError("compute_times_ms must be a 1D sequence of >= 2 chunks")
    if hop_duration_ms <= 0.0:
        raise ValueError("hop_duration_ms must be positive")

    # Simulate chunk arrival timestamps: chunk 0 arrives at first_pcm_ms;
    # subsequent chunk i arrives at arrival[i-1] + max(compute_i, 0) (or paced by generation)
    arrivals = np.empty(ct.size, dtype=np.float64)
    arrivals[0] = first_pcm_ms
    for i in range(1, ct.size):
        arrivals[i] = arrivals[i - 1] + ct[i]

    icls = np.diff(arrivals)
    mean_icl = float(np.mean(icls))
    jitter_mad = float(np.mean(np.abs(icls - mean_icl)))
    jitter_std = float(np.std(icls))
    mean_rtf = float(np.mean(ct)) / hop_duration_ms
    rtfx = 1.0 / max(mean_rtf, 1e-12)

    # Playback deadline for chunk i (1-indexed): first_pcm_ms + jitter_buffer_ms + i * hop_duration_ms
    play_start = first_pcm_ms + jitter_buffer_ms
    interruptions = 0
    pause_ms = 0.0
    stalls = 0
    max_lateness_ms = 0.0
    for i in range(1, ct.size):
        deadline = play_start + i * hop_duration_ms
        lateness = arrivals[i] - deadline
        # A player that waits for a late block shifts all later deadlines.
        if lateness - pause_ms > 1e-9:
            interruptions += 1
            pause_ms = float(lateness)
        if lateness > 1e-9:
            stalls += 1
            max_lateness_ms = max(max_lateness_ms, float(lateness))

    return {
        "ttfb_ms": float(header_byte_ms),
        "ttfa_ms": float(first_pcm_ms),
        "header_illusion_gap_ms": float(first_pcm_ms - header_byte_ms),
        "mean_rtf": mean_rtf,
        "rtfx": rtfx,
        "mean_icl_ms": mean_icl,
        "jitter_mad_ms": jitter_mad,
        "jitter_std_ms": jitter_std,
        "stall_count": float(stalls),  # legacy count against the fixed clock
        "late_chunk_count": stalls,
        "interruption_count": interruptions,
        "pause_ms": pause_ms,
        "max_lateness_ms": max_lateness_ms,
    }


def speculative_codec_speedup(
    alpha_accept: float,
    draft_len: int,
    draft_cost_ratio: float = 0.12,
) -> dict[str, float]:
    """[Exact Algorithm] Expected accepted tokens and speedup of K-step speculative codec decoding (Ch. 13 §13.1.4, Eq. 13-6).

    Under geometric per-token acceptance probability alpha in [0, 1):
        E[accepted] = (1 - alpha^(K + 1)) / (1 - alpha)  (limits to K + 1 as alpha -> 1).
    Target verification costs 1 target pass; K draft steps cost K * draft_cost_ratio target passes.
    """
    if not (0.0 <= alpha_accept <= 1.0):
        raise ValueError("alpha_accept must lie in [0, 1]")
    if draft_len < 1 or draft_cost_ratio < 0.0:
        raise ValueError("draft_len >= 1 and draft_cost_ratio >= 0 required")
    if math.isclose(alpha_accept, 1.0, abs_tol=1e-12):
        expected_toks = float(draft_len + 1)
    else:
        expected_toks = (1.0 - alpha_accept ** (draft_len + 1)) / (1.0 - alpha_accept)
    step_cost = 1.0 + draft_len * draft_cost_ratio
    speedup = expected_toks / step_cost
    return {
        "expected_tokens_per_verify": expected_toks,
        "relative_step_cost": step_cost,
        "effective_speedup_x": speedup,
    }


# ---------------------------------------------------------------------------
# 4. Sliding-Window KV Eviction + RoPE Suffix Position Shift (llama.cpp-omni)
# ---------------------------------------------------------------------------

@dataclass
class SlidingKVState:
    """State tracker replicating llama.cpp-omni SlidingWindowConfig (4000 / 3500)."""
    system_preserve: int = 256
    high_water: int = 4000
    low_water: int = 3500
    units: list[int] = field(default_factory=list)
    n_past: int | None = None
    position_offset: int = 0
    total_evictions: int = 0
    total_discarded_tokens: int = 0

    def __post_init__(self) -> None:
        if not 0 <= self.system_preserve <= self.low_water < self.high_water:
            raise ValueError("require 0 <= system_preserve <= low_water < high_water")
        expected = self.system_preserve + sum(self.units)
        if any(unit < 1 for unit in self.units) or expected > self.high_water:
            raise ValueError("invalid initial KV units")
        if self.n_past is not None and self.n_past != expected:
            raise ValueError("n_past must equal the preserved prefix plus all active units")
        self.n_past = expected


def sliding_window_kv_append(state: SlidingKVState, unit_tokens: int) -> dict[str, int]:
    """[Exact Algorithm] Append multimodal unit with high/low-water hysteresis eviction (Ch. 13 §13.5.1).

    When n_past > high_water, evict oldest non-system units until n_past <= low_water
    (always preserving `system_preserve` prefix tokens), and shift surviving suffix RoPE
    positions left by `-n_discard`. Hysteresis (4000/3500) amortizes eviction cost across turns.
    """
    if isinstance(unit_tokens, bool) or not isinstance(unit_tokens, (int, np.integer)) or unit_tokens < 1:
        raise ValueError("unit_tokens must be >= 1")
    if state.low_water < state.system_preserve or state.high_water <= state.low_water:
        raise ValueError("require system_preserve <= low_water < high_water")

    # Keep the latest unit intact. Reject impossible evictions before modifying the cache.
    if state.n_past + unit_tokens > state.high_water and state.system_preserve + unit_tokens > state.low_water:
        raise ValueError("split the incoming unit so it fits beside the preserved prefix after eviction")
    state.units.append(unit_tokens)
    state.n_past += unit_tokens
    discarded_now = 0
    evicted_units_now = 0

    if state.n_past > state.high_water:
        while state.n_past > state.low_water and len(state.units) > 1:
            oldest = state.units.pop(0)
            state.n_past -= oldest
            discarded_now += oldest
            evicted_units_now += 1
        state.position_offset += discarded_now
        state.total_discarded_tokens += discarded_now
        if evicted_units_now > 0:
            state.total_evictions += 1

    return {
        "n_past": state.n_past,
        "discarded_now": discarded_now,
        "evicted_units_now": evicted_units_now,
        "position_offset": state.position_offset,
        "active_units": len(state.units),
    }


def verify_rope_suffix_shift(
    q_vec: np.ndarray,
    k_vec: np.ndarray,
    pos_q: int,
    pos_k: int,
    n_discard: int,
    *,
    base: float = 10000.0,
) -> dict[str, float]:
    """[Exact Algorithm] Verify RoPE inner-product invariance under suffix left-shift by -n_discard (Ch. 13 §13.5.1, Eq. 13-23).

    Compares:
    1) Original attention score: <R(pos_q) q, R(pos_k) k>
    2) Shifted score (llama_memory_seq_add(-n_discard)): <R(pos_q - n_discard) q, R(pos_k - n_discard) k>
    3) Broken unshifted cache score (key left at pos_k while new query gets pos_q - n_discard):
       creates a phantom relative distance gap of +n_discard!
    """
    if pos_k < n_discard or pos_q < n_discard:
        raise ValueError("surviving positions must satisfy pos >= n_discard")
    orig_dot = float(np.dot(rope_1d(q_vec, pos_q, base=base), rope_1d(k_vec, pos_k, base=base)))
    shifted_dot = float(
        np.dot(
            rope_1d(q_vec, pos_q - n_discard, base=base),
            rope_1d(k_vec, pos_k - n_discard, base=base),
        )
    )
    broken_dot = float(
        np.dot(
            rope_1d(q_vec, pos_q - n_discard, base=base),
            rope_1d(k_vec, pos_k, base=base),
        )
    )
    return {
        "original_dot": orig_dot,
        "shifted_dot": shifted_dot,
        "shift_invariance_err": abs(orig_dot - shifted_dot),
        "unshifted_hole_dot": broken_dot,
        "unshifted_hole_err": abs(orig_dot - broken_dot),
    }


# ---------------------------------------------------------------------------
# 5. VoxServe GPU SM Spatial Partitioning & 3-Lane Throughput Model (1x H100)
# ---------------------------------------------------------------------------

def voxserve_sm_partition_eval(
    lm_sms: int,
    codec_sms: int,
    *,
    total_sms: int = 132,
    urgent_preemption: bool = True,
    async_host_loop: bool = True,
    slo_ttfa_ms: float = 200.0,
    lm_step_ms_full_gpu: float = 13.0,
    codec_chunk_ms_full_gpu: float = 5.2,
    chunk_audio_ms: float = 80.0,
    avg_utterance_chunks: int = 24,
) -> dict[str, float | str | bool | None]:
    """[Stylized Model] Analytical throughput & SLO-capacity model for single-GPU SM partitioning (Ch. 13 §13.2.3, Eq. 13-8).

    Epistemic note: sub-linear SM scaling exponents (0.55 memory-bound LM, 0.82 compute-bound codec)
    and preemption factors are calibrated to the VoxServe 132-SM H100 empirical profile rather than
    a cycle-accurate GPU warp simulator.
    Models two coupled GPU stages (SpeechLM decode + streaming neural codec vocoder) on a
    132-SM H100 under a 200 ms TTFA SLO and zero-stall inter-chunk deadline (80 ms):
    - No spatial split (codec_sms == 0): LM and codec serialize on the full GPU, introducing
      head-of-line blocking jitter (p99 contention penalty) whenever long LM batches delay
      codec chunks or codec bursts block first-token LM steps.
    - Imbalanced split (e.g. 116 / 16 SM): Codec partition throughput drops below arrival
      demand, starving playback deadlines even while LM SMs sit under-utilized.
    - Balanced split (e.g. 100 / 32 SM) + 3-lane urgent preemption: LM and background codec
      overlap spatially with near-zero head-of-line blocking, while urgent first/near-deadline
      chunks preempt full GPU to hold p99 TTFA <= 200 ms.
    """
    if lm_sms < 1 or codec_sms < 0 or (lm_sms + codec_sms) > total_sms:
        raise ValueError("require lm_sms >= 1, codec_sms >= 0, lm_sms + codec_sms <= total_sms")
    durations = (slo_ttfa_ms, chunk_audio_ms, lm_step_ms_full_gpu, codec_chunk_ms_full_gpu)
    if not all(math.isfinite(x) and x > 0 for x in durations) or avg_utterance_chunks < 1:
        raise ValueError("SLO, timing inputs and chunk count must be positive")

    # Sub-linear SM scaling exponent (memory-bound LM scales gently ~0.55; compute-bound codec ~0.82)
    lm_speed_frac = (lm_sms / total_sms) ** 0.55
    host_factor = 1.0 if async_host_loop else 0.78

    if codec_sms == 0:
        # Serialized full-GPU execution: both share 132 SMs sequentially
        lm_eff_ms = lm_step_ms_full_gpu / host_factor
        codec_eff_ms = codec_chunk_ms_full_gpu / host_factor
        # Effective per-request GPU-ms per 80 ms frame (LM amortized across active batch B_eff ~ 28)
        lm_cap_rps = 50.0 * host_factor
        codec_cap_rps = 1000.0 / (codec_eff_ms * avg_utterance_chunks) * 18.0
        # Serialization head-of-line penalty hurts p99 far more than p90
        p90_cap = min(lm_cap_rps, codec_cap_rps) * 0.84
        p99_cap = p90_cap * (0.72 if urgent_preemption else 0.38)
        bottleneck = "serialization_contention"
    else:
        codec_speed_frac = (codec_sms / total_sms) ** 0.82
        lm_eff_ms = (lm_step_ms_full_gpu / lm_speed_frac) / host_factor
        codec_eff_ms = (codec_chunk_ms_full_gpu / codec_speed_frac) / host_factor
        # Peak concurrent requests sustained by each SM partition under 200 ms TTFA + 80 ms ICL
        lm_cap_rps = 58.8 * lm_speed_frac * host_factor
        codec_cap_rps = 160.0 * codec_speed_frac * host_factor
        raw_cap = min(lm_cap_rps, codec_cap_rps)
        # Urgent full-GPU lane keeps p99 tightly coupled to p90 (small gap ~8% vs ~25% without)
        p90_cap = raw_cap * (0.97 if urgent_preemption else 0.86)
        p99_cap = p90_cap * (0.917 if urgent_preemption else 0.76)
        bottleneck = "codec_sm_starved" if codec_cap_rps < lm_cap_rps else "lm_sm_bound"

    # The throughput coefficients describe only the original workload and SLO.
    # A different latency target cannot change the predicted first-chunk time.
    calibrated = (total_sms == 132 and durations == (200., 80., 13., 5.2) and avg_utterance_chunks == 24)
    base_first_chunk_ms = (lm_step_ms_full_gpu + codec_chunk_ms_full_gpu) if urgent_preemption else (lm_eff_ms + codec_eff_ms)
    est_p95_ttfa_ms = base_first_chunk_ms * (2.6 if codec_sms > 0 else 4.2)
    return {
        "lm_sms": float(lm_sms),
        "codec_sms": float(codec_sms),
        "lm_partition_cap_rps": lm_cap_rps if calibrated else None,
        "codec_partition_cap_rps": codec_cap_rps if calibrated else None,
        "slo_90_rps": p90_cap if calibrated else None,
        "slo_99_rps": p99_cap if calibrated else None,
        "est_p95_ttfa_ms": est_p95_ttfa_ms,
        "p95_meets_target": est_p95_ttfa_ms <= slo_ttfa_ms,
        "bottleneck": bottleneck if calibrated else None,
    }


def inter_stage_hidden_state_bw_gb_s(
    batch_size: int,
    token_rate_hz: float,
    hidden_dim: int,
    bytes_per_elem: int = 2,
) -> dict[str, float]:
    """[Exact Algorithm] Inter-stage IPC bandwidth for Thinker->Talker hidden states vs. token IDs (Ch. 13 §13.2.2, Eq. 13-7)."""
    if min(batch_size, hidden_dim, bytes_per_elem) < 1 or token_rate_hz <= 0.0:
        raise ValueError("inputs must be strictly positive")
    hidden_bytes_s = float(batch_size) * token_rate_hz * float(hidden_dim) * float(bytes_per_elem)
    token_id_bytes_s = float(batch_size) * token_rate_hz * 4.0  # int32 token ID
    return {
        "hidden_bw_mb_s": hidden_bytes_s / 1e6,
        "hidden_bw_gb_s": hidden_bytes_s / 1e9,
        "token_id_bw_kb_s": token_id_bytes_s / 1e3,
        "bandwidth_inflation_x": hidden_bytes_s / token_id_bytes_s,
    }
