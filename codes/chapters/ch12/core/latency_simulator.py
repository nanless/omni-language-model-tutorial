"""Pure-NumPy V2V latency, real-time transport/DSP, and unit-economics kernels for Ch. 12.

Textbook anchors: Chapter 12 (§12.1.1, §12.2.1–§12.2.4, §12.3.3, §12.4.1–§12.4.3),
Equations (12-3)–(12-9) and (12-12)–(12-18).

Epistemic scope:
  - [Exact Algorithm]: Closed-form shifted log-normal moments (Eq. 12-3, 12-4),
    preemptive EagerEndOfTurn & clause chunker budgets (Eq. 12-6, 12-7),
    causal autocorrelation-gated PLC (Eq. 12-8), ITU-T G.711 mu-law companding (Eq. 12-9),
    NLMS adaptive AEC filter (Eq. 12-12), cascaded & quadratic S2S billing (Eq. 12-13..12-16),
    and H100 HBM concurrency / self-host breakeven accounting (Eq. 12-17, 12-18).
  - [Mechanistic Toy]: Monte Carlo V2V tail-amplification simulator (Eq. 12-5),
    WebRTC UDP vs. WebSocket TCP HoL discrete-event transport model (§12.2.1),
    and 3-tap RIR echo-bleed VAD audit proxy for Chromium Bug 687574 (§12.3.3).

All kernels are strictly deterministic given explicit seeds and require zero GPU dependencies.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class StageSpec:
    """[Exact Algorithm] Shifted log-normal latency model for a single voice-pipeline hop (Ch. 12 §12.2.2, Eq. 12-3).

    L_i = floor_ms + LogNormal(mu_ln, sigma_ln), where median = floor_ms + exp(mu_ln).
    Setting sigma_ln = 0.0 yields a strictly deterministic constant stage.
    Why shifted log-normal: physical lower bounds (RTT, codec frame) set `floor_ms`, while
    queueing/GC/scheduling jitter creates a right-skewed tail controlled by `sigma_ln`.
    """

    name: str
    floor_ms: float
    median_excess_ms: float
    sigma_ln: float = 0.35

    def __post_init__(self) -> None:
        if self.floor_ms < 0.0:
            raise ValueError("floor_ms must be non-negative")
        if self.median_excess_ms < 0.0:
            raise ValueError("median_excess_ms must be non-negative")
        if self.sigma_ln < 0.0:
            raise ValueError("sigma_ln must be non-negative")

    @property
    def median_ms(self) -> float:
        return self.floor_ms + self.median_excess_ms

    @property
    def mean_ms(self) -> float:
        if self.median_excess_ms == 0.0:
            return self.floor_ms
        return self.floor_ms + self.median_excess_ms * math.exp(0.5 * self.sigma_ln ** 2)

    @property
    def var_ms2(self) -> float:
        if self.median_excess_ms == 0.0 or self.sigma_ln == 0.0:
            return 0.0
        s2 = self.sigma_ln ** 2
        return (self.median_excess_ms ** 2) * (math.exp(s2) - 1.0) * math.exp(s2)


def analytic_stage_sum_moments(stages: Sequence[StageSpec]) -> dict[str, float]:
    """[Exact Algorithm] Closed-form mean, variance, std, and sum-of-medians for independent hops (Ch. 12 §12.2.2, Eq. 12-3–12-4)."""
    if not stages:
        raise ValueError("stages must be non-empty")
    sum_medians = sum(s.median_ms for s in stages)
    mean_total = sum(s.mean_ms for s in stages)
    var_total = sum(s.var_ms2 for s in stages)
    return {
        "n_stages": float(len(stages)),
        "sum_stage_medians_ms": sum_medians,
        "analytic_mean_ms": mean_total,
        "analytic_var_ms2": var_total,
        "analytic_std_ms": math.sqrt(var_total),
    }


def simulate_v2v_latency(
    stages: Sequence[StageSpec],
    *,
    n_trials: int = 10000,
    seed: int = 1001,
    overlap_ms: float = 0.0,
    correlated_jitter_prob: float = 0.0,
    correlated_spike_ms: float = 0.0,
) -> dict[str, object]:
    """[Mechanistic Toy] Simulate end-to-end V2V critical-path latency percentiles across serial hops (Ch. 12 §12.2.2, Eq. 12-3–12-5).

    Why percentiles diverge from sum-of-medians: even independent right-skewed hops push the
    sum's P95/P99 well above sum(P50_i) because P(at least one tail hop) = 1 - (1 - alpha)^M.
    Returns sample P50/P90/P95/P99, mean, std, per-stage P50/P95 shares, and tail-amplification
    ratios relative to the naive sum of stage medians.
    """
    if not stages:
        raise ValueError("stages must be non-empty")
    if n_trials <= 0:
        raise ValueError("n_trials must be positive")
    rng = np.random.default_rng(seed)

    stage_draws = np.zeros((len(stages), n_trials), dtype=np.float64)  # (M_stages, N_trials)
    stage_summary: list[dict[str, float | str]] = []
    for idx, st in enumerate(stages):
        if st.median_excess_ms == 0.0 or st.sigma_ln == 0.0:
            draws = np.full(n_trials, st.median_ms, dtype=np.float64)  # (N_trials,)
        else:
            mu_ln = math.log(st.median_excess_ms)
            draws = st.floor_ms + rng.lognormal(mean=mu_ln, sigma=st.sigma_ln, size=n_trials)  # (N_trials,)
        stage_draws[idx] = draws
        stage_summary.append(
            {
                "name": st.name,
                "p50_ms": float(np.percentile(draws, 50)),
                "p95_ms": float(np.percentile(draws, 95)),
                "mean_ms": float(np.mean(draws)),
            }
        )

    total = np.sum(stage_draws, axis=0) - overlap_ms  # (N_trials,) critical-path latency per turn
    if not (0.0 <= correlated_jitter_prob <= 1.0):
        raise ValueError("correlated_jitter_prob must lie in [0, 1]")
    p_s = float(correlated_jitter_prob) if (correlated_jitter_prob > 0.0 and correlated_spike_ms > 0.0) else 0.0
    delta_s = float(correlated_spike_ms) if p_s > 0.0 else 0.0
    if p_s > 0.0:
        spikes = (rng.random(n_trials) < p_s).astype(np.float64)
        total = total + spikes * delta_s
    total = np.maximum(total, 0.0)

    moments = analytic_stage_sum_moments(stages)
    sum_medians = max(moments["sum_stage_medians_ms"] - overlap_ms, 1e-9)
    analytic_mean = max(moments["analytic_mean_ms"] - overlap_ms + p_s * delta_s, 0.0)
    analytic_var = moments["analytic_var_ms2"] + p_s * (1.0 - p_s) * (delta_s ** 2)
    analytic_std = math.sqrt(max(analytic_var, 0.0))
    p50 = float(np.percentile(total, 50))
    p90 = float(np.percentile(total, 90))
    p95 = float(np.percentile(total, 95))
    p99 = float(np.percentile(total, 99))
    mean_sim = float(np.mean(total))
    std_sim = float(np.std(total, ddof=1)) if n_trials > 1 else 0.0

    return {
        "n_trials": n_trials,
        "sum_stage_medians_ms": sum_medians,
        "analytic_mean_ms": analytic_mean,
        "analytic_std_ms": analytic_std,
        "mean_ms": mean_sim,
        "std_ms": std_sim,
        "p50_ms": p50,
        "p90_ms": p90,
        "p95_ms": p95,
        "p99_ms": p99,
        "tail_ratio_p95_over_sum_p50": p95 / sum_medians,
        "tail_ratio_p99_over_p50": p99 / max(p50, 1e-9),
        "sla_500ms_pass_rate": float(np.mean(total <= 500.0)),
        "sla_800ms_pass_rate": float(np.mean(total <= 800.0)),
        "stages": stage_summary,
    }


def preemptive_generation_savings(
    base_v2v_ms: float,
    llm_ttft_ms: float,
    eager_lead_ms: float,
    false_resume_prob: float,
    speculative_cost_fraction: float = 0.65,
) -> dict[str, float]:
    """[Exact Algorithm] Latency savings vs. speculative compute waste for EagerEndOfTurn (Ch. 12 §12.2.3, Eq. 12-6).

    When EagerEndOfTurn fires `eager_lead_ms` before final EOT:
      - With prob (1 - p_resume), user indeed stops -> masks min(eager_lead_ms, llm_ttft_ms).
      - With prob p_resume, user resumes speaking -> speculative decode discarded (0 ms saved,
        adds speculative_cost_fraction of a turn's LLM prefill/first-token compute).
    """
    if not (0.0 <= false_resume_prob <= 1.0):
        raise ValueError("false_resume_prob must lie in [0, 1]")
    masked_on_hit = min(max(eager_lead_ms, 0.0), max(llm_ttft_ms, 0.0))
    expected_saved_ms = (1.0 - false_resume_prob) * masked_on_hit
    effective_v2v_ms = base_v2v_ms - expected_saved_ms
    expected_llm_compute_multiplier = 1.0 + false_resume_prob * speculative_cost_fraction
    return {
        "base_v2v_ms": base_v2v_ms,
        "masked_on_hit_ms": masked_on_hit,
        "expected_saved_ms": expected_saved_ms,
        "effective_v2v_ms": effective_v2v_ms,
        "compute_multiplier": expected_llm_compute_multiplier,
    }


def clause_chunker_latency_benefit(
    words_per_sec_llm: float,
    first_clause_words: int,
    full_sentence_words: int,
    tts_ttfb_ms: float,
    tts_rtf: float = 0.15,
    speaking_rate_wps: float = 2.6,
) -> dict[str, float]:
    """[Exact Algorithm] First-clause streaming chunking vs. full-sentence buffering latency (Ch. 12 §12.2.3, Eq. 12-7).

    Also verifies whether chunk 2 finishes synthesizing before chunk 1 finishes playback
    (hiding subsequent synthesis behind first-clause audio duration for glitch-free handoff).
    """
    if words_per_sec_llm <= 0.0 or speaking_rate_wps <= 0.0:
        raise ValueError("rates must be positive")
    if first_clause_words <= 0 or full_sentence_words < first_clause_words:
        raise ValueError("word counts must satisfy 0 < first_clause_words <= full_sentence_words")

    clause_wait_ms = 1000.0 * first_clause_words / words_per_sec_llm
    sentence_wait_ms = 1000.0 * full_sentence_words / words_per_sec_llm
    ttfa_clause_ms = clause_wait_ms + tts_ttfb_ms
    ttfa_sentence_ms = sentence_wait_ms + tts_ttfb_ms

    chunk1_play_ms = 1000.0 * first_clause_words / speaking_rate_wps
    rem_words = max(full_sentence_words - first_clause_words, 0)
    chunk2_llm_ms = 1000.0 * rem_words / words_per_sec_llm
    chunk2_play_ms = 1000.0 * rem_words / speaking_rate_wps
    chunk2_tts_ms = tts_ttfb_ms + chunk2_play_ms * tts_rtf
    chunk2_ready_after_c1_start_ms = max(0.0, chunk2_llm_ms + chunk2_tts_ms - tts_ttfb_ms)
    seamless_handoff = chunk2_ready_after_c1_start_ms <= chunk1_play_ms

    return {
        "clause_wait_ms": clause_wait_ms,
        "sentence_wait_ms": sentence_wait_ms,
        "ttfa_clause_ms": ttfa_clause_ms,
        "ttfa_sentence_ms": ttfa_sentence_ms,
        "ttfa_saved_ms": ttfa_sentence_ms - ttfa_clause_ms,
        "chunk1_play_ms": chunk1_play_ms,
        "chunk2_ready_ms": chunk2_ready_after_c1_start_ms,
        "seamless_handoff": 1.0 if seamless_handoff else 0.0,
    }


def simulate_webrtc_vs_tcp_hol(
    *,
    n_packets: int = 2000,
    frame_ms: float = 20.0,
    base_one_way_ms: float = 40.0,
    jitter_std_ms: float = 8.0,
    loss_rate: float = 0.05,
    jitter_buffer_ms: float = 40.0,
    seed: int = 1004,
) -> dict[str, float]:
    """[Mechanistic Toy] Compare WebRTC (UDP + jitter buffer + PLC drop) vs. WebSocket TCP HoL blocking (Ch. 12 §12.2.1).

    For WebRTC: each packet arrives at t_send + one_way + jitter; lost packets (prob=loss_rate)
    or packets arriving past jitter_buffer_ms are concealed via PLC without stalling later frames.
    For TCP WebSocket: a dropped packet stalls ALL subsequent packets in the receive queue until
    retransmission succeeds (RTO + exponential backoff), creating Head-of-Line (HoL) freeze cascades.
    """
    if not (0.0 <= loss_rate < 0.8):
        raise ValueError("loss_rate must lie in [0, 0.8)")
    rng = np.random.default_rng(seed)

    send_times = np.arange(n_packets, dtype=np.float64) * frame_ms  # (N_pkt,)
    net_jitter = np.maximum(0.0, rng.normal(0.0, jitter_std_ms, size=n_packets))  # (N_pkt,)
    lost = rng.random(n_packets) < loss_rate  # (N_pkt,) bool packet-drop mask

    # WebRTC UDP path: constant playout deadline = base_one_way + jitter_buffer
    udp_arrivals = send_times + base_one_way_ms + net_jitter
    udp_playout_delay = np.full(n_packets, base_one_way_ms + jitter_buffer_ms, dtype=np.float64)
    udp_late = (udp_arrivals - send_times) > (base_one_way_ms + jitter_buffer_ms)
    udp_concealed = lost | udp_late

    # TCP WebSocket path: reliable in-order delivery with HoL blocking.
    # Low-bitrate voice streams emit 1 packet / 20 ms, so fast-retransmit (3 dup ACKs)
    # often cannot fire before a conservative TCP Retransmission Timeout (RTO >= 200 ms).
    rtt_ms = 2.0 * base_one_way_ms
    rto_ms = max(200.0, 2.0 * rtt_ms)
    tcp_deliver_time = np.zeros(n_packets, dtype=np.float64)
    prev_deliver = 0.0
    for i in range(n_packets):
        penalty_ms = 0.0
        if lost[i]:
            # First loss incurs RTO; subsequent retries double (exponential backoff, capped)
            penalty_ms += rto_ms + jitter_std_ms
            backoff = rto_ms
            retries = 1
            while rng.random() < loss_rate and retries < 4:
                backoff = min(backoff * 2.0, 1200.0)
                penalty_ms += backoff
                retries += 1
        raw_arrival = send_times[i] + base_one_way_ms + net_jitter[i] + penalty_ms
        # In-order HoL constraint: packet i cannot be released before packet i-1
        deliver = max(raw_arrival, prev_deliver)
        tcp_deliver_time[i] = deliver
        prev_deliver = deliver

    tcp_delays = tcp_deliver_time - send_times
    # Stall event: inter-delivery gap > 2.5 * frame_ms (audible freeze)
    tcp_gaps = np.diff(tcp_deliver_time)
    tcp_freeze_events = int(np.sum(tcp_gaps > 2.5 * frame_ms))

    return {
        "loss_rate_pct": 100.0 * loss_rate,
        "webrtc_p50_ms": float(np.percentile(udp_playout_delay, 50)),
        "webrtc_p95_ms": float(np.percentile(udp_playout_delay, 95)),
        "webrtc_plc_rate_pct": 100.0 * float(np.mean(udp_concealed)),
        "tcp_p50_ms": float(np.percentile(tcp_delays, 50)),
        "tcp_p95_ms": float(np.percentile(tcp_delays, 95)),
        "tcp_p99_ms": float(np.percentile(tcp_delays, 99)),
        "tcp_max_ms": float(np.max(tcp_delays)),
        "tcp_freeze_events": float(tcp_freeze_events),
        "p95_blowup_ratio": float(np.percentile(tcp_delays, 95)) / float(np.percentile(udp_playout_delay, 95)),
    }


def sqnr_db(reference: np.ndarray, test: np.ndarray) -> float:
    """[Exact Algorithm] Signal-to-quantization/reconstruction noise ratio in dB (Ch. 12 §12.2.4)."""
    ref = np.asarray(reference, dtype=np.float64)  # (N,)
    tst = np.asarray(test, dtype=np.float64)  # (N,)
    err = ref - tst
    p_sig = float(np.mean(ref ** 2)) + 1e-18
    p_err = float(np.mean(err ** 2)) + 1e-18
    return 10.0 * math.log10(p_sig / p_err)


def log_spectral_distance_db(
    reference: np.ndarray,
    test: np.ndarray,
    *,
    n_fft: int = 512,
    hop_length: int = 160,
    floor_db: float = -60.0,
) -> float:
    """[Exact Algorithm] Frame-averaged Log-Spectral Distance (LSD, dB) with dynamic floor (Ch. 12 §12.2.4)."""
    ref = np.asarray(reference, dtype=np.float64)  # (N,)
    tst = np.asarray(test, dtype=np.float64)  # (N,)
    n = min(ref.size, tst.size)
    if n < n_fft:
        raise ValueError("signals shorter than n_fft")
    win = np.hanning(n_fft)
    # Standard dynamic-range floor (e.g., -60 dB relative to mean frame spectral peak)
    ref_specs: list[np.ndarray] = []
    tst_specs: list[np.ndarray] = []
    peak_p = 1e-12
    for start in range(0, n - n_fft + 1, hop_length):
        sr = np.abs(np.fft.rfft(ref[start : start + n_fft] * win)) ** 2
        st = np.abs(np.fft.rfft(tst[start : start + n_fft] * win)) ** 2
        peak_p = max(peak_p, float(np.max(sr)))
        ref_specs.append(sr)
        tst_specs.append(st)
    floor_p = peak_p * (10.0 ** (floor_db / 10.0))
    lsds: list[float] = []
    for sr, st in zip(ref_specs, tst_specs):
        diff_db = 10.0 * np.log10(np.maximum(sr, floor_p)) - 10.0 * np.log10(np.maximum(st, floor_p))
        lsds.append(float(np.sqrt(np.mean(diff_db ** 2))))
    return float(np.mean(lsds))


def apply_fft_bandpass(
    signal: np.ndarray,
    sample_rate: int,
    f_low: float,
    f_high: float,
    transition_hz: float = 120.0,
) -> np.ndarray:
    """[Exact Algorithm] Zero-phase raised-cosine spectral bandpass filter (Ch. 12 §12.2.4, PSTN/HFP cutoff)."""
    x = np.asarray(signal, dtype=np.float64)  # (N,)
    spec = np.fft.rfft(x)  # (N//2 + 1,)
    freqs = np.fft.rfftfreq(x.size, d=1.0 / sample_rate)  # (N//2 + 1,)
    mask = np.ones_like(freqs)  # (N//2 + 1,) raised-cosine spectral taper prevents Gibbs ringing

    if f_low > 0.0:
        lo_start = max(0.0, f_low - transition_hz)
        mask[freqs < lo_start] = 0.0
        in_lo = (freqs >= lo_start) & (freqs < f_low)
        if np.any(in_lo):
            u = (freqs[in_lo] - lo_start) / max(f_low - lo_start, 1e-9)
            mask[in_lo] = 0.5 * (1.0 - np.cos(np.pi * u))

    if f_high < 0.5 * sample_rate:
        hi_end = min(0.5 * sample_rate, f_high + transition_hz)
        mask[freqs > hi_end] = 0.0
        in_hi = (freqs > f_high) & (freqs <= hi_end)
        if np.any(in_hi):
            u = (freqs[in_hi] - f_high) / max(hi_end - f_high, 1e-9)
            mask[in_hi] = 0.5 * (1.0 + np.cos(np.pi * u))

    return np.fft.irfft(spec * mask, n=x.size)


def mulaw_encode_decode(signal: np.ndarray, mu: float = 255.0) -> np.ndarray:
    """[Exact Algorithm] Symmetric mid-tread ITU-T G.711 mu-law 8-bit companding over [-1, 1] (Ch. 12 §12.2.4, Eq. 12-9).

    Why logarithmic companding: compresses loud amplitudes and allocates fine quantization steps
    near zero, preserving soft consonants (-32 dBFS) with ~+17 dB higher SQNR than 8-bit linear PCM.
    """
    x = np.clip(np.asarray(signal, dtype=np.float64), -1.0, 1.0)  # (N,)
    # Forward companding: F(x) = sgn(x) * ln(1 + mu * |x|) / ln(1 + mu)
    fx = np.sign(x) * np.log1p(mu * np.abs(x)) / math.log1p(mu)
    # Symmetric 8-bit sign+7-bit magnitude quantization (exact 0 -> 0, no DC offset on silence)
    fx_q = np.round(fx * 127.0) / 127.0
    # Inverse expanding: F^-1(y) = sgn(y) * ((1 + mu)^|y| - 1) / mu
    return np.sign(fx_q) * (np.expm1(np.abs(fx_q) * math.log1p(mu)) / mu)


def uniform_8bit_quantize(signal: np.ndarray) -> np.ndarray:
    """[Exact Algorithm] Symmetric mid-tread 8-bit linear PCM quantization over [-1, 1] for mu-law comparison (Ch. 12 §12.2.4)."""
    x = np.clip(np.asarray(signal, dtype=np.float64), -1.0, 1.0)  # (N,)
    return np.round(x * 127.0) / 127.0


def fricative_band_energy_ratio(
    signal: np.ndarray,
    sample_rate: int = 16000,
    band_low: float = 3800.0,
    band_high: float = 7600.0,
) -> float:
    """[Exact Algorithm] Fraction of spectral energy in the voiceless fricative band [3.8, 7.6] kHz (Ch. 12 §12.2.4)."""
    x = np.asarray(signal, dtype=np.float64)  # (N,)
    power = np.abs(np.fft.rfft(x)) ** 2  # (N//2 + 1,)
    freqs = np.fft.rfftfreq(x.size, d=1.0 / sample_rate)  # (N//2 + 1,)
    in_band = (freqs >= band_low) & (freqs <= band_high)
    total = float(np.sum(power)) + 1e-18
    return float(np.sum(power[in_band]) / total)


def _generate_loss_mask(n_frames: int, loss_rate: float, burst_prob: float, seed: int) -> np.ndarray:
    """Deterministic Gilbert-Elliott-style bursty packet loss mask avoiding frame 0."""
    rng = np.random.default_rng(seed)
    target_drops = max(1, int(round(n_frames * loss_rate))) if loss_rate > 0.0 else 0
    target_drops = min(target_drops, max(0, n_frames - 4))
    mask = np.zeros(n_frames, dtype=bool)
    if target_drops == 0:
        return mask

    # Construct bursty loss pattern matching exact target_drops for clean reproducible comparisons
    drops = 0
    idx = 2
    # Candidate burst starts spread across active frames
    while drops < target_drops:
        start = int(rng.integers(2, max(3, n_frames - 2)))
        if mask[start]:
            idx = (idx + 1) % max(n_frames - 2, 1)
            continue
        burst_len = 2 if (rng.random() < burst_prob and drops + 2 <= target_drops and start + 1 < n_frames - 1) else 1
        for k in range(burst_len):
            if start + k < n_frames - 1 and not mask[start + k]:
                mask[start + k] = True
                drops += 1
                if drops >= target_drops:
                    break
    return mask


def _estimate_pitch_period(prev_frame: np.ndarray, sample_rate: int) -> tuple[int, float]:
    """Fast autocorrelation pitch-lag and periodicity estimator over [65, 320] Hz for causal PLC."""
    min_lag = max(16, int(round(sample_rate / 320.0)))
    max_lag = min(prev_frame.size // 2, int(round(sample_rate / 65.0)))
    if max_lag <= min_lag:
        return max(1, prev_frame.size // 2), 0.0
    centered = prev_frame - np.mean(prev_frame)
    best_lag = min_lag
    best_corr = -1.0
    for lag in range(min_lag, max_lag + 1):
        a = centered[:-lag]
        b = centered[lag:]
        denom = math.sqrt(float(np.dot(a, a) * np.dot(b, b))) + 1e-12
        c = float(np.dot(a, b)) / denom
        if c > best_corr:
            best_corr = c
            best_lag = lag
    return best_lag, max(0.0, best_corr)


def simulate_packet_loss_plc(
    signal: np.ndarray,
    *,
    sample_rate: int = 16000,
    frame_ms: float = 20.0,
    loss_rate: float = 0.05,
    burst_prob: float = 0.30,
    mode: str = "linear_plc",
    seed: int = 1005,
    loss_mask: np.ndarray | None = None,
) -> dict[str, object]:
    """[Exact Algorithm] 20 ms frame packet loss with zero-fill vs. causal autocorrelation-gated PLC (Ch. 12 §12.2.4, Eq. 12-8).

    Why voiced/unvoiced gating: blindly repeating periodic pitch cycles across voiceless fricatives
    creates metallic buzz; gating on autocorrelation >= 0.45 switches to exponential decay on transients.
    Returns reconstructed waveform `(N,)`, drop mask `(n_frames,)`, SNR (dB), LSD (dB), and
    frame-boundary click energy (mean squared jump across lost-frame edges).
    """
    if mode not in {"zero", "linear_plc"}:
        raise ValueError(f"unsupported PLC mode: {mode!r}")
    x = np.asarray(signal, dtype=np.float64)  # (N,)
    frame_len = int(round(sample_rate * frame_ms / 1000.0))
    n_frames = x.size // frame_len
    if n_frames < 4:
        raise ValueError("signal too short for packet loss simulation")

    if loss_mask is None:
        mask = _generate_loss_mask(n_frames, loss_rate, burst_prob, seed)
    else:
        mask = np.asarray(loss_mask, dtype=bool)
        if mask.size != n_frames:
            raise ValueError("loss_mask length must equal n_frames")

    y = x.copy()
    consecutive = 0
    fade_n = min(32, frame_len // 4)
    fade_in = np.linspace(0.0, 1.0, fade_n, dtype=np.float64)
    fade_out = 1.0 - fade_in

    for f_idx in range(n_frames):
        s0 = f_idx * frame_len
        s1 = s0 + frame_len
        if not mask[f_idx]:
            if consecutive > 0 and mode == "linear_plc" and f_idx > 0:
                # Smooth OLA transition back into recovered real packet
                prev_tail = y[s0 - fade_n : s0].copy()
                # Linearly blend edge to remove hard step click
                edge_delta = y[s0] - y[s0 - 1]
                y[s0 : s0 + fade_n] = y[s0 : s0 + fade_n] - edge_delta * fade_out
                _ = prev_tail
            consecutive = 0
            continue

        consecutive += 1
        if mode == "zero":
            y[s0:s1] = 0.0
        else:
            # Causal pitch-periodic extrapolation from preceding received audio + decay
            hist_start = max(0, s0 - frame_len)
            hist = y[hist_start:s0]
            if hist.size < 32 or float(np.max(np.abs(hist))) < 1e-6:
                y[s0:s1] = 0.0
            else:
                lag, periodicity = _estimate_pitch_period(hist, sample_rate)
                t_u = np.linspace(0.0, 1.0, frame_len, dtype=np.float64)
                if periodicity >= 0.45:
                    # Voiced segment: pitch-synchronous periodic extrapolation + gentle decay
                    cycle = hist[-lag:]
                    reps = int(math.ceil(frame_len / lag)) + 1
                    extrap = np.tile(cycle, reps)[:frame_len]
                    decay = (0.80 ** (consecutive - 1)) * (1.0 - 0.20 * t_u)
                    extrap = extrap * decay
                else:
                    # Unvoiced / transient segment: damped exponential envelope fade to avoid phase-cancel MSE
                    extrap = hist[-1] * np.exp(-8.0 * t_u) * (0.5 ** (consecutive - 1))
                # Match sample continuity at left boundary
                left_gap = extrap[0] - y[s0 - 1]
                extrap[:fade_n] -= left_gap * fade_out
                y[s0:s1] = extrap

    # Measure boundary click jump energy right at lost frame edges
    edge_jumps: list[float] = []
    for f_idx in range(1, n_frames):
        if mask[f_idx] or mask[f_idx - 1]:
            pos = f_idx * frame_len
            jump_rec = abs(y[pos] - y[pos - 1])
            jump_ref = abs(x[pos] - x[pos - 1])
            edge_jumps.append((jump_rec - jump_ref) ** 2)
    click_mse = float(np.mean(edge_jumps)) if edge_jumps else 0.0

    return {
        "signal": y,
        "loss_mask": mask,
        "n_frames": n_frames,
        "n_lost_frames": int(np.sum(mask)),
        "actual_loss_rate": float(np.mean(mask)),
        "snr_db": sqnr_db(x, y),
        "lsd_db": log_spectral_distance_db(x, y),
        "boundary_click_mse": click_mse,
    }


def simulate_aec_echo_bleed(
    near_end: np.ndarray,
    far_end: np.ndarray,
    *,
    sample_rate: int = 16000,
    rir_delay_ms: float = 24.0,
    echo_gain: float = 0.38,
    aec_erle_db: float = 0.0,
    vad_rms_threshold: float = 0.045,
) -> dict[str, object]:
    """[Mechanistic Toy] Far-end TTS leaking into mic capture — Chromium Bug 687574 vs. WebRTC AEC3 (Ch. 12 §12.3.3).

    Constructs a 3-tap room impulse response (direct + two early reflections), attenuates by
    `aec_erle_db`, and evaluates false self-interruption rate during far-end-only speech frames.
    """
    near = np.asarray(near_end, dtype=np.float64)  # (N,)
    far = np.asarray(far_end, dtype=np.float64)  # (N,)
    n = min(near.size, far.size)
    near = near[:n]
    far = far[:n]

    d0 = max(1, int(round(sample_rate * rir_delay_ms / 1000.0)))
    d1 = d0 + int(round(sample_rate * 0.011))
    d2 = d0 + int(round(sample_rate * 0.023))
    rir_len = d2 + 1
    rir = np.zeros(rir_len, dtype=np.float64)
    rir[d0] = echo_gain
    rir[d1] = -0.45 * echo_gain
    rir[d2] = 0.25 * echo_gain

    echo_raw = np.convolve(far, rir, mode="full")[:n]
    atten = 10.0 ** (-aec_erle_db / 20.0)
    residual_echo = echo_raw * atten
    mic_capture = near + residual_echo

    # Frame-level VAD audit over 20 ms frames where far-end is active & near-end is silent
    frame_len = int(round(sample_rate * 0.020))
    n_frames = n // frame_len
    far_only_frames = 0
    false_barge_ins = 0
    for idx in range(n_frames):
        sl = slice(idx * frame_len, (idx + 1) * frame_len)
        rms_near = float(np.sqrt(np.mean(near[sl] ** 2)))
        rms_far = float(np.sqrt(np.mean(far[sl] ** 2)))
        rms_mic = float(np.sqrt(np.mean(mic_capture[sl] ** 2)))
        if rms_far >= vad_rms_threshold and rms_near < 0.005:
            far_only_frames += 1
            if rms_mic >= vad_rms_threshold:
                false_barge_ins += 1

    false_rate = false_barge_ins / max(far_only_frames, 1)
    echo_power_db = 10.0 * math.log10(float(np.mean(residual_echo ** 2)) + 1e-12)
    return {
        "mic_capture": mic_capture,
        "residual_echo": residual_echo,
        "far_only_frames": far_only_frames,
        "false_barge_in_frames": false_barge_ins,
        "false_barge_in_rate": false_rate,
        "residual_echo_power_db": echo_power_db,
    }


def nlms_aec_convergence_sim(
    far_end: np.ndarray,
    rir: np.ndarray,
    *,
    sample_rate: int = 16000,
    filter_len: int = 128,
    step_size: float = 0.45,
    eps: float = 1e-4,
    window_ms: float = 250.0,
    ambient_noise_std: float = 0.002,
    seed: int = 10081,
) -> dict[str, object]:
    """[Exact Algorithm] Pure-NumPy NLMS adaptive AEC convergence tracker (Ch. 12 §12.3.3, Eq. 12-12).

    Why the 0..2.5 s cold-start leak matters: before adaptive filter weights `w` lock onto the
    room impulse response `h`, residual echo triggers false barge-ins unless guarded at call start.
    """
    x = np.asarray(far_end, dtype=np.float64)  # (N,) far-end speaker reference
    h = np.asarray(rir, dtype=np.float64)  # (L_rir,) true room impulse response
    n = x.size
    rng = np.random.default_rng(seed)
    echo = np.convolve(x, h, mode="full")[:n]  # (N,) acoustic echo at microphone
    mic_noise = rng.standard_normal(n) * ambient_noise_std if ambient_noise_std > 0.0 else np.zeros(n)
    mic = echo + mic_noise  # (N,) desired signal d[n]

    w = np.zeros(filter_len, dtype=np.float64)  # (L_f,) adaptive FIR tap weights
    err = np.zeros(n, dtype=np.float64)  # (N,) residual echo error e[n]
    # Use a padded view for fast dot products
    x_pad = np.concatenate([np.zeros(filter_len - 1, dtype=np.float64), x])
    for t in range(n):
        x_vec = x_pad[t : t + filter_len][::-1]
        y_hat = float(np.dot(w, x_vec))
        e_t = mic[t] - y_hat
        err[t] = e_t
        norm = float(np.dot(x_vec, x_vec)) + eps
        w += (step_size / norm) * e_t * x_vec

    win_n = max(1, int(round(sample_rate * window_ms / 1000.0)))
    n_wins = n // win_n
    erle_curve_db: list[float] = []
    for idx in range(n_wins):
        sl = slice(idx * win_n, (idx + 1) * win_n)
        p_in = float(np.mean(mic[sl] ** 2)) + 1e-12
        p_out = float(np.mean(err[sl] ** 2)) + 1e-12
        erle_curve_db.append(10.0 * math.log10(p_in / p_out))

    return {
        "erle_curve_db": erle_curve_db,
        "initial_erle_db": erle_curve_db[0] if erle_curve_db else 0.0,
        "final_erle_db": erle_curve_db[-1] if erle_curve_db else 0.0,
        "residual_error": err,
    }


# ---------------------------------------------------------------------------
# Voice Agent Unit Economics & Self-Hosted GPU Breakeven (Dec 2026 Snapshot)
# ---------------------------------------------------------------------------

def cascaded_cost_per_min(
    *,
    call_duration_min: float = 5.0,
    n_turns: int = 10,
    stt_per_min: float = 0.0065,
    llm_input_per_m: float = 0.25,
    llm_cached_input_per_m: float = 0.025,
    llm_output_per_m: float = 2.00,
    prompt_tokens: int = 1000,
    turn_text_growth: int = 100,
    output_tokens_per_turn: int = 50,
    tts_per_1k_chars: float = 0.040,
    agent_talk_ratio: float = 0.40,
    chars_per_active_min: float = 850.0,
    barge_in_waste_ratio: float = 0.20,
    transport_per_min: float = 0.0065,
) -> dict[str, float]:
    """[Exact Algorithm] Per-minute unit economics for a cascaded STT -> LLM -> TTS voice agent (Ch. 12 §12.4.1, Eq. 12-13).

    Why TTS dominates over LLM: modern fast LLMs cost <$0.001/min with prefix caching, whereas
    billed TTS characters scale with `(1 + barge_in_waste_ratio)` due to faster-than-real-time synthesis.
    """
    if call_duration_min <= 0.0 or n_turns <= 0:
        raise ValueError("call_duration_min and n_turns must be positive")

    # Multi-turn text LLM tokens: sum_{k=1}^K (P0 + (k-1)*Delta)
    total_llm_in = n_turns * prompt_tokens + (n_turns * (n_turns - 1) // 2) * turn_text_growth
    # Turn 1 prefix + each turn's fresh delta are uncached; prior accumulated prefix is cached
    uncached_llm_in = prompt_tokens + (n_turns - 1) * turn_text_growth
    cached_llm_in = total_llm_in - uncached_llm_in
    total_llm_out = n_turns * output_tokens_per_turn

    llm_call_usd = (
        uncached_llm_in * llm_input_per_m
        + cached_llm_in * llm_cached_input_per_m
        + total_llm_out * llm_output_per_m
    ) / 1e6
    llm_per_min = llm_call_usd / call_duration_min

    # TTS billed on synthesized chars = heard chars * (1 + barge_in_waste_ratio)
    heard_chars_per_min = agent_talk_ratio * chars_per_active_min
    synth_chars_per_min = heard_chars_per_min * (1.0 + barge_in_waste_ratio)
    tts_per_min = (synth_chars_per_min / 1000.0) * tts_per_1k_chars
    tts_zero_barge_per_min = (heard_chars_per_min / 1000.0) * tts_per_1k_chars

    total_per_min = stt_per_min + llm_per_min + tts_per_min + transport_per_min
    return {
        "stt_per_min": stt_per_min,
        "llm_per_min": llm_per_min,
        "tts_per_min": tts_per_min,
        "tts_barge_in_surcharge_per_min": tts_per_min - tts_zero_barge_per_min,
        "transport_per_min": transport_per_min,
        "total_per_min": total_per_min,
        "total_call_usd": total_per_min * call_duration_min,
        "llm_share_pct": 100.0 * llm_per_min / total_per_min,
        "tts_share_pct": 100.0 * tts_per_min / total_per_min,
        "transport_share_pct": 100.0 * transport_per_min / total_per_min,
    }


def gemini_billing_options() -> dict[str, float | bool]:
    """Per-turn teaching assumptions shared by E12-14 and figure 52."""
    return dict(
        audio_in_tok_per_turn=750.0,
        audio_out_tok_per_turn=300.0,
        audio_in_price_per_m=3.0,
        audio_cached_price_per_m=3.0,
        audio_out_price_per_m=12.0,
        text_prompt_tokens=1000.0,
        text_out_tok_per_turn=80.0,
        text_in_price_per_m=0.75,
        text_cached_price_per_m=0.75,
        text_out_price_per_m=4.50,
        cache_enabled=False,
    )


def s2s_quadratic_billing(
    *,
    n_turns: int = 10,
    call_duration_min: float = 5.0,
    audio_in_tok_per_turn: float = 120.0,
    audio_out_tok_per_turn: float = 240.0,
    audio_in_price_per_m: float = 32.0,
    audio_cached_price_per_m: float = 0.40,
    audio_out_price_per_m: float = 64.0,
    text_prompt_tokens: float = 1000.0,
    text_out_tok_per_turn: float = 40.0,
    text_in_price_per_m: float = 4.0,
    text_cached_price_per_m: float = 0.40,
    text_out_price_per_m: float = 24.0,
    cache_enabled: bool = True,
    compression_trigger_tokens: float | None = None,
    compression_window_tokens: float | None = None,
    video_tok_per_turn: float = 0.0,
    video_in_price_per_m: float = 1.0,
) -> dict[str, float]:
    """[Exact Algorithm] Multi-turn O(K^2) S2S billing with prompt caching & sliding compression (Ch. 12 §12.4.2, Eq. 12-14–12-16).

    Why O(K^2) explodes on cache busting: mutating the system prefix or injecting dynamic RAG text
    invalidates KV prefix caching, re-billing the triangular sum K(K-1)/2 of audio history at full rate.
    Supports:
      - OpenAI Realtime (cached vs prefix-mutation cache miss)
      - Google Gemini 4 Live / 3.8 Live & Amazon Nova 2 Sonic (no caching; optional
        contextWindowCompression bounding history at O(1) per turn)
      - Optional 1 FPS live video token compounding.
    """
    if n_turns <= 0 or call_duration_min <= 0.0:
        raise ValueError("n_turns and call_duration_min must be positive")
    if compression_trigger_tokens is not None and compression_window_tokens is None:
        raise ValueError("compression_window_tokens required when compression_trigger_tokens is set")

    hist_audio = 0.0
    hist_video = 0.0
    total_fresh_audio_in = 0.0
    total_resent_audio_hist = 0.0
    total_audio_out = 0.0
    total_fresh_video_in = 0.0
    total_resent_video_hist = 0.0
    total_fresh_text_in = 0.0
    total_cached_text_in = 0.0
    total_text_out = 0.0

    for k in range(1, n_turns + 1):
        # Context window compression (e.g., Gemini contextWindowCompression)
        if compression_trigger_tokens is not None and compression_window_tokens is not None:
            total_ctx = text_prompt_tokens + hist_audio + hist_video
            if total_ctx > compression_trigger_tokens:
                # Retain sliding_window proportionally across audio & video history
                keep_media = max(0.0, compression_window_tokens - text_prompt_tokens)
                media_total = hist_audio + hist_video
                if media_total > 0.0:
                    ratio = min(1.0, keep_media / media_total)
                    hist_audio *= ratio
                    hist_video *= ratio

        total_fresh_audio_in += audio_in_tok_per_turn
        total_resent_audio_hist += hist_audio
        total_audio_out += audio_out_tok_per_turn

        total_fresh_video_in += video_tok_per_turn
        total_resent_video_hist += hist_video

        if k == 1 or not cache_enabled:
            total_fresh_text_in += text_prompt_tokens
        else:
            total_cached_text_in += text_prompt_tokens
        total_text_out += text_out_tok_per_turn

        # Completed turn appends both user audio + agent audio (and video) to session history
        hist_audio += audio_in_tok_per_turn + audio_out_tok_per_turn
        hist_video += video_tok_per_turn

    hist_audio_rate = audio_cached_price_per_m if cache_enabled else audio_in_price_per_m
    hist_video_rate = (0.1 * video_in_price_per_m) if cache_enabled else video_in_price_per_m

    cost_fresh_audio = total_fresh_audio_in * audio_in_price_per_m / 1e6
    cost_hist_audio = total_resent_audio_hist * hist_audio_rate / 1e6
    cost_audio_out = total_audio_out * audio_out_price_per_m / 1e6
    cost_text = (
        total_fresh_text_in * text_in_price_per_m
        + total_cached_text_in * text_cached_price_per_m
        + total_text_out * text_out_price_per_m
    ) / 1e6
    cost_video = (
        total_fresh_video_in * video_in_price_per_m
        + total_resent_video_hist * hist_video_rate
    ) / 1e6

    total_usd = cost_fresh_audio + cost_hist_audio + cost_audio_out + cost_text + cost_video
    return {
        "n_turns": float(n_turns),
        "fresh_audio_in_tokens": total_fresh_audio_in,
        "resent_audio_hist_tokens": total_resent_audio_hist,
        "audio_out_tokens": total_audio_out,
        "cost_fresh_audio_usd": cost_fresh_audio,
        "cost_hist_audio_usd": cost_hist_audio,
        "cost_audio_out_usd": cost_audio_out,
        "cost_text_usd": cost_text,
        "cost_video_usd": cost_video,
        "total_call_usd": total_usd,
        "per_min_usd": total_usd / call_duration_min,
        "history_share_pct": 100.0 * cost_hist_audio / max(total_usd, 1e-12),
    }


DUPLEX_FLAT_RATE_PRESETS: dict[str, dict[str, float]] = {
    "gemini-live-duplex-1": {
        "audio_only_usd_per_min": 0.09,
        "audio_video_usd_per_min": 0.105,
        "standby_usd_per_min": 0.02,
        "default_backend_llm_usd_per_min": 0.0,
    },
    "gpt-live-1.2": {
        "audio_only_usd_per_min": 0.05,
        "audio_video_usd_per_min": 0.07,
        "standby_usd_per_min": 0.02,
        "default_backend_llm_usd_per_min": 0.008,
    },
    "meta-muse": {
        "audio_only_usd_per_min": 0.02,
        "audio_video_usd_per_min": 0.02,
        "standby_usd_per_min": 0.0,
        "default_backend_llm_usd_per_min": 0.0,
    },
    "muse-realtime-voice-1.0": {
        "audio_only_usd_per_min": 0.02,
        "audio_video_usd_per_min": 0.02,
        "standby_usd_per_min": 0.0,
        "default_backend_llm_usd_per_min": 0.0,
    },
}


def gemini_live_1_cached_billing(
    *,
    n_turns: int = 10,
    call_duration_min: float = 5.0,
    audio_in_tok_per_turn: float = 750.0,
    audio_out_tok_per_turn: float = 300.0,
    audio_in_price_per_m: float = 3.0,
    audio_out_price_per_m: float = 12.0,
    text_prompt_tokens: float = 1000.0,
    text_out_tok_per_turn: float = 80.0,
    text_in_price_per_m: float = 0.75,
    text_out_price_per_m: float = 4.50,
    implicit_cache_discount: float = 0.95,
    include_video_1fps: bool = False,
    video_1fps_usd_per_min: float = 0.015,
) -> dict[str, float]:
    """[Exact Algorithm] Google ``gemini-live-1`` (2026-12-16 GA) billing with 95% implicit cache + $0.015/min 1 FPS video.

    Replaces the pre-2026-12-16 no-cache Gemini Live cost curve while keeping
    ``s2s_quadratic_billing`` intact for legacy comparison and cache-miss audits.
    """
    if not (0.0 <= implicit_cache_discount < 1.0):
        raise ValueError("implicit_cache_discount must lie in [0, 1)")
    if video_1fps_usd_per_min < 0.0:
        raise ValueError("video_1fps_usd_per_min must be non-negative")

    cache_multiplier = 1.0 - implicit_cache_discount
    cached_res = s2s_quadratic_billing(
        n_turns=n_turns,
        call_duration_min=call_duration_min,
        audio_in_tok_per_turn=audio_in_tok_per_turn,
        audio_out_tok_per_turn=audio_out_tok_per_turn,
        audio_in_price_per_m=audio_in_price_per_m,
        audio_cached_price_per_m=audio_in_price_per_m * cache_multiplier,
        audio_out_price_per_m=audio_out_price_per_m,
        text_prompt_tokens=text_prompt_tokens,
        text_out_tok_per_turn=text_out_tok_per_turn,
        text_in_price_per_m=text_in_price_per_m,
        text_cached_price_per_m=text_in_price_per_m * cache_multiplier,
        text_out_price_per_m=text_out_price_per_m,
        cache_enabled=True,
    )
    nocache_res = s2s_quadratic_billing(
        n_turns=n_turns,
        call_duration_min=call_duration_min,
        audio_in_tok_per_turn=audio_in_tok_per_turn,
        audio_out_tok_per_turn=audio_out_tok_per_turn,
        audio_in_price_per_m=audio_in_price_per_m,
        audio_cached_price_per_m=audio_in_price_per_m,
        audio_out_price_per_m=audio_out_price_per_m,
        text_prompt_tokens=text_prompt_tokens,
        text_out_tok_per_turn=text_out_tok_per_turn,
        text_in_price_per_m=text_in_price_per_m,
        text_cached_price_per_m=text_in_price_per_m,
        text_out_price_per_m=text_out_price_per_m,
        cache_enabled=False,
    )

    video_call_usd = (video_1fps_usd_per_min * call_duration_min) if include_video_1fps else 0.0
    total_call_usd = cached_res["total_call_usd"] + video_call_usd
    per_min_usd = total_call_usd / call_duration_min
    nocache_total_usd = nocache_res["total_call_usd"] + video_call_usd
    nocache_per_min_usd = nocache_total_usd / call_duration_min

    return {
        "n_turns": float(n_turns),
        "call_duration_min": float(call_duration_min),
        "implicit_cache_discount_pct": 100.0 * implicit_cache_discount,
        "audio_cached_price_per_m": audio_in_price_per_m * cache_multiplier,
        "cost_fresh_audio_usd": cached_res["cost_fresh_audio_usd"],
        "cost_hist_audio_usd": cached_res["cost_hist_audio_usd"],
        "cost_audio_out_usd": cached_res["cost_audio_out_usd"],
        "cost_text_usd": cached_res["cost_text_usd"],
        "cost_video_usd": video_call_usd,
        "total_call_usd": total_call_usd,
        "per_min_usd": per_min_usd,
        "nocache_per_min_usd": nocache_per_min_usd,
        "cache_saving_pct": 100.0 * (1.0 - per_min_usd / max(nocache_per_min_usd, 1e-12)),
        "nocache_to_cached_ratio": nocache_per_min_usd / max(per_min_usd, 1e-12),
        "history_share_pct": 100.0 * cached_res["cost_hist_audio_usd"] / max(total_call_usd, 1e-12),
    }


def flat_per_second_duplex_billing(
    *,
    preset: str | None = "gemini-live-duplex-1",
    active_audio_sec: float = 240.0,
    active_av_sec: float = 0.0,
    standby_sec: float = 60.0,
    audio_only_usd_per_min: float | None = None,
    audio_video_usd_per_min: float | None = None,
    standby_usd_per_min: float | None = None,
    backend_llm_usd_per_min: float | None = None,
    background_thinking_usd: float = 0.0,
) -> dict[str, float | str]:
    """[Exact Algorithm] Linear per-second full-duplex session billing (2026-12-25 snapshot).

    Supports named presets:
      - ``"gemini-live-duplex-1"``: ``$0.09/min`` audio, ``$0.105/min`` AV, ``$0.02/min`` standby
      - ``"gpt-live-1.2"``: ``$0.05/min`` audio, ``$0.07/min`` AV, ``$0.02/min`` standby (+ backend LLM)
      - ``"meta-muse"`` / ``"muse-realtime-voice-1.0"``: ``$0.02/min`` flat audio
    Because session fees scale strictly O(T) with wall-clock seconds rather than O(K^2) turns,
    long multi-turn dialogues avoid prefix-cache-miss bill shock.
    """
    if min(active_audio_sec, active_av_sec, standby_sec, background_thinking_usd) < 0.0:
        raise ValueError("durations and background_thinking_usd must be non-negative")
    total_sec = active_audio_sec + active_av_sec + standby_sec
    if total_sec <= 0.0:
        raise ValueError("total session duration must be strictly positive")

    if preset is not None:
        key = preset.strip().lower()
        if key not in DUPLEX_FLAT_RATE_PRESETS:
            raise ValueError(f"unknown duplex preset {preset!r}; choose from {sorted(DUPLEX_FLAT_RATE_PRESETS)}")
        cfg = DUPLEX_FLAT_RATE_PRESETS[key]
        r_audio = cfg["audio_only_usd_per_min"] if audio_only_usd_per_min is None else float(audio_only_usd_per_min)
        r_av = cfg["audio_video_usd_per_min"] if audio_video_usd_per_min is None else float(audio_video_usd_per_min)
        r_standby = cfg["standby_usd_per_min"] if standby_usd_per_min is None else float(standby_usd_per_min)
        r_backend = (
            cfg["default_backend_llm_usd_per_min"]
            if backend_llm_usd_per_min is None
            else float(backend_llm_usd_per_min)
        )
        label = key
    else:
        if audio_only_usd_per_min is None:
            raise ValueError("audio_only_usd_per_min is required when preset is None")
        r_audio = float(audio_only_usd_per_min)
        r_av = float(audio_only_usd_per_min if audio_video_usd_per_min is None else audio_video_usd_per_min)
        r_standby = float(0.0 if standby_usd_per_min is None else standby_usd_per_min)
        r_backend = float(0.0 if backend_llm_usd_per_min is None else backend_llm_usd_per_min)
        label = "custom"

    if min(r_audio, r_av, r_standby, r_backend) < 0.0:
        raise ValueError("rates must be non-negative")

    active_audio_usd = (active_audio_sec / 60.0) * r_audio
    active_av_usd = (active_av_sec / 60.0) * r_av
    standby_usd = (standby_sec / 60.0) * r_standby
    active_min = (active_audio_sec + active_av_sec) / 60.0
    backend_llm_usd = active_min * r_backend
    total_call_usd = active_audio_usd + active_av_usd + standby_usd + backend_llm_usd + background_thinking_usd
    total_min = total_sec / 60.0

    return {
        "preset": label,
        "total_duration_sec": float(total_sec),
        "total_duration_min": float(total_min),
        "audio_only_usd_per_min": r_audio,
        "audio_video_usd_per_min": r_av,
        "standby_usd_per_min": r_standby,
        "active_audio_usd": active_audio_usd,
        "active_av_usd": active_av_usd,
        "standby_usd": standby_usd,
        "backend_llm_usd": backend_llm_usd,
        "background_thinking_usd": float(background_thinking_usd),
        "total_call_usd": total_call_usd,
        "per_min_usd": total_call_usd / total_min,
        "per_sec_usd": total_call_usd / total_sec,
    }


def hbm_bandwidth_concurrency_ceiling(
    *,
    hbm_bw_tb_s: float = 3.35,
    model_weights_gb: float = 14.7,
    kv_per_stream_gb: float = 0.45,
    frame_rate_hz: float = 12.5,
    active_decode_duty_cycle: float = 1.0,
    bw_efficiency: float = 0.65,
    latency_budget_ms: float = 80.0,
) -> dict[str, float]:
    """[Exact Algorithm] First-principles HBM bandwidth ceiling for real-time voice decode (Ch. 12 §12.4.3, Eq. 12-17).

    In memory-bandwidth-bound autoregressive decode, each step reads model weights + active KV.
    Continuous full-duplex models (duty_cycle=1.0) decode every 80 ms frame even during silence,
    whereas disaggregated Thinker/Talker continuous batching shares weight reads across active
    speaking slots (duty_cycle < 1.0) and amortizes weight bandwidth across batched streams.
    """
    eff_bw_gb_s = hbm_bw_tb_s * 1000.0 * bw_efficiency
    step_time_weights_ms = 1000.0 * model_weights_gb / eff_bw_gb_s
    # Remaining bandwidth headroom inside latency_budget_ms for batched KV reads & frame overhead
    max_kv_gb_per_step = max(0.0, eff_bw_gb_s * (latency_budget_ms / 1000.0) - model_weights_gb)
    # Simple serial-vs-batched upper bound
    tokens_per_sec_capacity = eff_bw_gb_s / max(model_weights_gb + kv_per_stream_gb, 1e-6)
    unbatched_streams = tokens_per_sec_capacity / (frame_rate_hz * max(active_decode_duty_cycle, 1e-6))
    return {
        "effective_bw_gb_s": eff_bw_gb_s,
        "single_weight_read_ms": step_time_weights_ms,
        "max_kv_gb_per_step": max_kv_gb_per_step,
        "unbatched_stream_ceiling": unbatched_streams,
    }


def self_host_gpu_unit_cost(
    *,
    gpu_hourly_usd: float = 3.50,
    k_max_streams: float = 40.0,
    effective_utilization: float = 0.35,
    transport_per_min: float = 0.001,
    monthly_ops_usd: float = 15000.0,
    monthly_minutes: float = 500000.0,
    min_ha_nodes: int = 2,
) -> dict[str, float]:
    """[Exact Algorithm] Self-hosted GPU per-minute cost with diurnal utilization, HA floor & MLOps (Ch. 12 §12.4.3, Eq. 12-18)."""
    if gpu_hourly_usd <= 0.0 or k_max_streams <= 0.0 or not (0.0 < effective_utilization <= 1.0):
        raise ValueError("invalid GPU cost, k_max_streams, or utilization")
    if monthly_minutes <= 0.0:
        raise ValueError("monthly_minutes must be positive")

    ideal_compute_per_min = gpu_hourly_usd / (60.0 * k_max_streams)
    diurnal_compute_per_min = gpu_hourly_usd / (60.0 * k_max_streams * effective_utilization)
    # High-availability floor: at least min_ha_nodes GPUs running 24x7 (730 hr/mo)
    ha_monthly_gpu_usd = min_ha_nodes * gpu_hourly_usd * 730.0
    ha_floor_compute_per_min = ha_monthly_gpu_usd / monthly_minutes
    effective_compute_per_min = max(diurnal_compute_per_min, ha_floor_compute_per_min)
    ops_per_min = monthly_ops_usd / monthly_minutes
    total_per_min = effective_compute_per_min + transport_per_min + ops_per_min

    return {
        "ideal_compute_per_min": ideal_compute_per_min,
        "diurnal_compute_per_min": diurnal_compute_per_min,
        "ha_monthly_gpu_usd": ha_monthly_gpu_usd,
        "effective_compute_per_min": effective_compute_per_min,
        "ops_per_min": ops_per_min,
        "variable_self_per_min": diurnal_compute_per_min + transport_per_min,
        "total_per_min": total_per_min,
    }


def self_host_breakeven_minutes(
    *,
    api_per_min: float,
    self_variable_per_min: float = 0.006,
    monthly_ops_usd: float = 15000.0,
    diurnal_peak_to_avg: float = 3.5,
    monthly_compute_floor_usd: float = 0.0,
    transport_per_min: float = 0.0,
) -> dict[str, float]:
    """Solve both branches of Eq. 12-18. Variable cost already includes transport."""
    if min(monthly_ops_usd, monthly_compute_floor_usd, transport_per_min) < 0 or transport_per_min > self_variable_per_min:
        raise ValueError("invalid cost decomposition")
    margin = api_per_min - self_variable_per_min
    if margin < 0 or (margin == 0 and (monthly_ops_usd > 0 or (api_per_min == transport_per_min and monthly_compute_floor_usd > 0))):
        return {
            "margin_per_min": margin,
            "breakeven_monthly_minutes": math.inf,
            "avg_concurrent_calls": math.inf,
            "peak_concurrent_calls": math.inf,
        }
    incremental = monthly_ops_usd / margin if margin > 0 else 0.0
    fixed = monthly_ops_usd + monthly_compute_floor_usd
    m_star = max(incremental, fixed / (api_per_min - transport_per_min) if fixed else 0.0)
    # 1 month = 730 hours = 43,800 minutes
    avg_conc = m_star / 43800.0
    peak_conc = avg_conc * diurnal_peak_to_avg
    return {
        "margin_per_min": margin,
        "breakeven_monthly_minutes": m_star,
        "avg_concurrent_calls": avg_conc,
        "peak_concurrent_calls": peak_conc,
    }
