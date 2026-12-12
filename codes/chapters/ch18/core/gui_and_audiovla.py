"""Chapter 18 core sub-module 3: Adaptive vision, Voice-to-GUI & embodied Audio-VLA.

Textbook anchor: Chapter 18 §18.4 (Eq. 18-15) & §18.5 (Eq. 18-16..17-22)
  - §18.4.1–17.4.2: LiveKit-style adaptive 1.0/0.3 FPS screen-token throttling (Eq. 18-15)
    and Voice-to-GUI hybrid DOM/pixel dispatch, barge-in rollback & confirmation gate
  - §18.5.2: Causal contact-microphone high-frequency impact/slip transient detector
    (Eq. 18-16..17-18) rejecting low-frequency robot servo hum
  - §18.5.3: VoiceGuard safety-critical stopping-distance kinematics (Eq. 18-19..17-20)
    and SocialVLA paralinguistic + visual + verbal log-odds failure gateway (Eq. 18-21)
  - §18.5.4: Smart-glasses hybrid edge-cloud power, thermal & battery budget (Eq. 18-22)

Epistemic classification:
  - [Exact Algorithm]: adaptive_vision_token_budget, contact_acoustic_transient_detector,
    voiceguard_brake_distance_budget, social_vla_failure_gateway,
    smart_glasses_edge_cloud_energy_budget
  - [Mechanistic Toy]: voice_gui_dispatch_and_rollback

Zero GPU, zero external dependencies beyond NumPy + Python standard library.
"""
from __future__ import annotations

import math

import numpy as np

from codes.chapters.ch18.core.multiclock_sync import _as_finite_array, _require_finite_scalar

__all__ = [
    "adaptive_vision_token_budget",
    "contact_acoustic_transient_detector",
    "smart_glasses_edge_cloud_energy_budget",
    "social_vla_failure_gateway",
    "voice_gui_dispatch_and_rollback",
    "voiceguard_brake_distance_budget",
]


def adaptive_vision_token_budget(
    duration_s: float,
    *,
    active_ratio: float = 0.25,
    active_fps: float = 1.0,
    idle_fps: float = 0.3,
    naive_fps: float = 1.0,
    tokens_per_frame: int = 258,
    price_per_1m_vision_tokens_usd: float = 1.0,
) -> dict:
    """[Exact Algorithm] Vision token & cost savings from adaptive 1.0 / 0.3 FPS throttling.

    Textbook anchor: Ch 18 §18.4.1, Eq. (18-15), Experiment E18-07.
    """
    dur = _require_finite_scalar(duration_s, "duration_s", min_val=0.0, strict_min=True)
    ratio = _require_finite_scalar(active_ratio, "active_ratio", min_val=0.0)
    if ratio > 1.0:
        raise ValueError("active_ratio must be in [0, 1]")
    a_fps = _require_finite_scalar(active_fps, "active_fps", min_val=0.0, strict_min=True)
    i_fps = _require_finite_scalar(idle_fps, "idle_fps", min_val=0.0)
    n_fps = _require_finite_scalar(naive_fps, "naive_fps", min_val=0.0, strict_min=True)
    price = _require_finite_scalar(price_per_1m_vision_tokens_usd, "price_per_1m_vision_tokens_usd", min_val=0.0)

    # Eq. (18-15): time-weighted effective frame rate under active/idle gating.
    eff_fps = ratio * a_fps + (1.0 - ratio) * i_fps
    adaptive_frames = dur * eff_fps
    naive_frames = dur * n_fps
    adaptive_tokens = adaptive_frames * tokens_per_frame
    naive_tokens = naive_frames * tokens_per_frame
    reduction_pct = 100.0 * (1.0 - adaptive_tokens / naive_tokens)

    return {
        "effective_fps": eff_fps,
        "adaptive_frames": adaptive_frames,
        "naive_frames": naive_frames,
        "adaptive_tokens": adaptive_tokens,
        "naive_tokens": naive_tokens,
        "token_reduction_pct": reduction_pct,
        "adaptive_cost_usd": adaptive_tokens * price / 1e6,
        "naive_cost_usd": naive_tokens * price / 1e6,
    }


def voice_gui_dispatch_and_rollback(
    steps: list[dict],
    *,
    barge_in_time_s: float | None = None,
    confirmation_granted: bool = False,
) -> dict:
    """[Mechanistic Toy] Voice-to-GUI hybrid DOM/pixel dispatch, barge-in rollback & gate.

    Textbook anchor: Ch 18 §18.4.2, Experiment E18-08.
    Why mandatory confirmation gate: GUI actions run asynchronously over seconds while
    speech barge-in can arrive mid-trajectory, so irreversible commits (payments, deletes)
    must never execute speculatively without explicit voice confirmation.
    """
    t_cursor = 0.0
    executed: list[str] = []
    rolled_back: list[str] = []
    cancelled: list[str] = []
    blocked_confirmation: list[str] = []
    dom_latency_s = 0.0
    pixel_latency_s = 0.0
    state = "COMPLETED"

    for idx, step in enumerate(steps):
        name = str(step["name"])
        grounding = str(step.get("grounding", "dom"))
        lat = _require_finite_scalar(step["latency_s"], f"step[{idx}].latency_s", min_val=0.0, strict_min=True)
        irreversible = bool(step.get("irreversible", False))

        # Cancel in-flight & queued steps and roll back reversible edits on user barge-in.
        if barge_in_time_s is not None and t_cursor + lat >= barge_in_time_s:
            cancelled = [str(s["name"]) for s in steps[idx:]]
            rolled_back = [
                str(s["name"])
                for s in reversed(steps[:idx])
                if bool(s.get("reversible_state_mutation", True)) and not bool(s.get("irreversible", False))
            ]
            t_cursor = max(t_cursor, float(barge_in_time_s))
            state = "INTERRUPTED_AND_ROLLED_BACK"
            break

        # Enforce hard spoken confirmation gate before any irreversible state mutation.
        if irreversible and not confirmation_granted:
            blocked_confirmation = [name]
            cancelled = [str(s["name"]) for s in steps[idx + 1 :]]
            state = "AWAITING_VOICE_CONFIRMATION"
            break

        t_cursor += lat
        executed.append(name)
        if grounding == "dom":
            dom_latency_s += lat
        else:
            pixel_latency_s += lat

    return {
        "final_state": state,
        "elapsed_s": t_cursor,
        "executed_steps": executed,
        "rolled_back_steps": rolled_back,  # legacy name for this simulated log
        "compensation_plan": rolled_back.copy(),
        "cancelled_steps": cancelled,
        "blocked_confirmation_steps": blocked_confirmation,
        "dom_latency_s": dom_latency_s,
        "pixel_latency_s": pixel_latency_s,
    }


def contact_acoustic_transient_detector(
    signal: np.ndarray,
    *,
    sample_rate: int = 16000,
    frame_ms: float = 10.0,
    hop_ms: float = 5.0,
    hf_cutoff_hz: float = 2000.0,
    z_thresh: float = 5.0,
) -> dict:
    """[Exact Algorithm] Offline contact-event annotation using a baseline prefix.

    Textbook anchor: Ch 18 §18.5.2, Eq. (18-16)–(18-18), Experiment E18-09.
    High-pass isolation (f >= hf_cutoff_hz) strips <1 kHz geared actuator hum; causal
    median/MAD after calibration marks active frames. Gap filling reads the next frame.
    The final label uses the whole event. Fourth-moment kurtosis and
    duration separate sharp snap-fit 'impact_click' from sustained 'frictional_slip'.
    """
    sig = _as_finite_array(signal, "signal", ndim=1)  # (N,)
    n_fft = max(32, int(round(sample_rate * frame_ms / 1000.0)))
    hop = max(1, int(round(sample_rate * hop_ms / 1000.0)))
    if sig.size < n_fft:
        raise ValueError("signal shorter than one analysis frame")

    n_frames = 1 + (sig.size - n_fft) // hop
    win = np.hanning(n_fft)  # (L,)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)  # (F,)
    hf_mask = freqs >= hf_cutoff_hz
    lf_mask = (freqs > 0.0) & (freqs < hf_cutoff_hz)
    if not np.any(hf_mask):
        raise ValueError("hf_cutoff_hz exceeds Nyquist frequency")

    hf_energy = np.empty(n_frames, dtype=np.float64)  # (T_f,)
    lf_energy = np.empty(n_frames, dtype=np.float64)  # (T_f,)
    for i in range(n_frames):
        frame = sig[i * hop : i * hop + n_fft] * win  # (L,)
        mag2 = np.abs(np.fft.rfft(frame)) ** 2  # (F,)
        hf_energy[i] = float(np.mean(mag2[hf_mask]))
        lf_energy[i] = float(np.mean(mag2[lf_mask])) + 1e-18

    # Eq. (18-16) & Eq. (18-17): high-band log energy and robust MAD scale from causal prefix.
    hf_db = 10.0 * np.log10(hf_energy + 1e-18)  # (T_f,)
    n_base = max(10, min(n_frames // 4, 80))
    base = hf_db[:n_base]
    med = float(np.median(base))
    mad = float(np.median(np.abs(base - med)))
    sigma_rob = max(1.4826 * mad, 0.25)
    z_scores = (hf_db - med) / sigma_rob  # (T_f,)

    active = z_scores >= z_thresh  # (T_f,) bool
    bridged = active.copy()
    for i in range(1, n_frames - 1):
        if not bridged[i] and bridged[i - 1] and bridged[i + 1]:
            bridged[i] = True

    events: list[dict] = []
    i = 0
    while i < n_frames:
        if bridged[i]:
            start = i
            while i < n_frames and bridged[i]:
                i += 1
            end = i  # exclusive
            dur_ms = (end - start) * hop_ms
            s0 = start * hop
            s1 = min(sig.size, (end - 1) * hop + n_fft)
            seg = sig[s0:s1]
            spec = np.fft.rfft(seg)
            seg_freqs = np.fft.rfftfreq(seg.size, d=1.0 / sample_rate)
            spec[seg_freqs < hf_cutoff_hz] = 0.0
            seg_hf = np.fft.irfft(spec, n=seg.size)
            # Eq. (18-18): 4th-moment kurtosis separates impulsive snap-fit (>5) from slip (~3-4).
            var = float(np.mean(seg_hf ** 2)) + 1e-18
            kurt = float(np.mean(seg_hf ** 4) / (var ** 2))
            label = "impact_click" if (dur_ms <= 60.0 and kurt >= 5.0) else "frictional_slip"
            events.append({
                "start_s": start * hop / sample_rate,
                "end_s": ((end - 1) * hop + n_fft) / sample_rate,
                "duration_ms": dur_ms,
                "peak_z": float(np.max(z_scores[start:end])),
                "hf_kurtosis": kurt,
                "event_type": label,
            })
        else:
            i += 1

    hum_ratio_db = float(10.0 * np.log10(np.mean(lf_energy[:n_base]) / (np.mean(hf_energy[:n_base]) + 1e-18)))

    return {
        "frame_times_s": (np.arange(n_frames) * hop) / sample_rate,
        "frame_ready_s": (np.arange(n_frames) * hop + n_fft) / sample_rate,
        "baseline_ready_s": ((len(base) - 1) * hop + n_fft) / sample_rate,
        "hf_db": hf_db,
        "z_scores": z_scores,
        "baseline_median_db": med,
        "baseline_sigma_db": sigma_rob,
        "hum_rejection_db": hum_ratio_db,
        "events": events,
    }


def voiceguard_brake_distance_budget(
    *,
    v0_mps: float,
    a_brake_mps2: float,
    t_audio_frame_ms: float = 20.0,
    t_detect_ms: float = 35.0,
    t_bus_ms: float = 10.0,
    t_llm_ms: float = 0.0,
    t_action_chunk_residual_ms: float = 0.0,
    safety_clearance_m: float = 0.15,
) -> dict:
    """[Exact Algorithm] Newtonian stopping-distance budget for VoiceGuard vs. chunk-blocked VLA.

    Textbook anchor: Ch 18 §18.5.3, Eq. (18-19)–(18-20), Experiment E18-10 & Fig. 79.
    Kinematics: d_stop = v0 * t_react + v0^2 / (2 * a_brake); inverting d_stop(v_max) = d_clear
    yields the exact maximum safe manipulator speed under any reaction latency stack.
    """
    v0 = _require_finite_scalar(v0_mps, "v0_mps", min_val=0.0)
    a = _require_finite_scalar(a_brake_mps2, "a_brake_mps2", min_val=0.0, strict_min=True)
    tf = _require_finite_scalar(t_audio_frame_ms, "t_audio_frame_ms", min_val=0.0)
    td = _require_finite_scalar(t_detect_ms, "t_detect_ms", min_val=0.0)
    tb = _require_finite_scalar(t_bus_ms, "t_bus_ms", min_val=0.0)
    tl = _require_finite_scalar(t_llm_ms, "t_llm_ms", min_val=0.0)
    tc = _require_finite_scalar(t_action_chunk_residual_ms, "t_action_chunk_residual_ms", min_val=0.0)
    d_clear = _require_finite_scalar(safety_clearance_m, "safety_clearance_m", min_val=0.0, strict_min=True)

    # Eq. (18-19): reaction travel + constant-deceleration braking distance.
    t_react_ms = tf + td + tb + tl + tc
    t_react_s = t_react_ms / 1000.0
    d_react_m = v0 * t_react_s
    d_decel_m = (v0 ** 2) / (2.0 * a)
    d_stop_m = d_react_m + d_decel_m
    # Eq. (18-20): positive root of v^2/(2a) + t_react*v - d_clear = 0.
    v_max_mps = a * (math.sqrt(t_react_s ** 2 + 2.0 * d_clear / a) - t_react_s)

    return {
        "t_react_ms": t_react_ms,
        "t_react_s": t_react_s,
        "d_react_m": d_react_m,
        "d_decel_m": d_decel_m,
        "d_stop_m": d_stop_m,
        "safety_clearance_m": d_clear,
        "clearance_margin_m": d_clear - d_stop_m,
        "safe": d_stop_m <= d_clear + 1e-12,
        "v_max_safe_mps": v_max_mps,
    }


def social_vla_failure_gateway(
    p_gasp_stream: np.ndarray,
    p_visual_recoil_stream: np.ndarray,
    p_verbal_stop_stream: np.ndarray,
    *,
    frame_ms: float = 40.0,
    llr_threshold: float = 3.5,
    prior_fail: float = 0.05,
) -> dict:
    """[Exact Algorithm] SocialVLA causal Bayesian log-odds fusion gateway.

    Textbook anchor: Ch 18 §18.5.3, Eq. (18-21), Experiment E18-11.
    Why subtract base_logit per channel: each marginal detector already embeds prior_fail,
    so summing log-likelihood ratios (logit(p_c) - logit(prior)) avoids triple-counting
    the base rate while allowing early gasp + visual recoil cues to fire before verbal ASR.
    """
    pg = np.clip(_as_finite_array(p_gasp_stream, "p_gasp_stream", ndim=1), 1e-4, 1.0 - 1e-4)  # (T,)
    pv = np.clip(_as_finite_array(p_visual_recoil_stream, "p_visual_recoil_stream", ndim=1), 1e-4, 1.0 - 1e-4)  # (T,)
    ps = np.clip(_as_finite_array(p_verbal_stop_stream, "p_verbal_stop_stream", ndim=1), 1e-4, 1.0 - 1e-4)  # (T,)
    if not (pg.shape == pv.shape == ps.shape):
        raise ValueError("All three probability streams must share shape (T,)")
    fms = _require_finite_scalar(frame_ms, "frame_ms", min_val=0.0, strict_min=True)
    prior = _require_finite_scalar(prior_fail, "prior_fail", min_val=0.0, strict_min=True)
    if prior >= 1.0:
        raise ValueError("prior_fail must lie strictly in (0, 1)")

    def _logit(p: np.ndarray) -> np.ndarray:
        return np.log(p / (1.0 - p))

    base_logit = math.log(prior / (1.0 - prior))
    # Eq. (18-21): conditionally independent multimodal log-likelihood ratio sum.
    fused_llr = (_logit(pg) - base_logit) + (_logit(pv) - base_logit) + (_logit(ps) - base_logit)  # (T,)
    verbal_only_llr = _logit(ps) - base_logit  # (T,)

    fused_hits = np.flatnonzero(fused_llr >= llr_threshold)
    verbal_hits = np.flatnonzero(verbal_only_llr >= llr_threshold)

    fused_trigger_ms = float(fused_hits[0] * fms) if fused_hits.size > 0 else None
    verbal_trigger_ms = float(verbal_hits[0] * fms) if verbal_hits.size > 0 else None
    latency_saved_ms = (
        verbal_trigger_ms - fused_trigger_ms
        if (fused_trigger_ms is not None and verbal_trigger_ms is not None)
        else None
    )

    return {
        "fused_llr": fused_llr,
        "verbal_only_llr": verbal_only_llr,
        "fused_trigger_ms": fused_trigger_ms,
        "verbal_only_trigger_ms": verbal_trigger_ms,
        "latency_saved_ms": latency_saved_ms,
    }


def smart_glasses_edge_cloud_energy_budget(
    *,
    battery_mah: float = 200.0,
    voltage_v: float = 3.85,
    base_system_mw: float = 160.0,
    edge_front_end_mw: float = 45.0,
    cloud_av_radio_mw: float = 1450.0,
    cloud_duty_cycle: float = 0.08,
    thermal_cap_mw: float = 800.0,
) -> dict:
    """[Exact Algorithm] Smart-glasses hybrid edge-cloud power, thermal & endurance budget.

    Textbook anchor: Ch 18 §18.5.4, Eq. (18-22), Experiment E18-12.
    """
    mah = _require_finite_scalar(battery_mah, "battery_mah", min_val=0.0, strict_min=True)
    volt = _require_finite_scalar(voltage_v, "voltage_v", min_val=0.0, strict_min=True)
    p_base = _require_finite_scalar(base_system_mw, "base_system_mw", min_val=0.0)
    p_edge = _require_finite_scalar(edge_front_end_mw, "edge_front_end_mw", min_val=0.0)
    p_cloud = _require_finite_scalar(cloud_av_radio_mw, "cloud_av_radio_mw", min_val=0.0)
    duty = _require_finite_scalar(cloud_duty_cycle, "cloud_duty_cycle", min_val=0.0)
    if duty > 1.0:
        raise ValueError("cloud_duty_cycle must be in [0, 1]")
    t_cap = _require_finite_scalar(thermal_cap_mw, "thermal_cap_mw", min_val=0.0, strict_min=True)

    # Eq. (18-22): duty-cycled edge-gated uplink cuts average temple power below thermal cap.
    energy_mwh = mah * volt
    always_on_mw = p_base + p_edge + p_cloud
    gated_mw = p_base + p_edge + duty * p_cloud

    always_on_min = 60.0 * energy_mwh / always_on_mw
    gated_min = 60.0 * energy_mwh / gated_mw

    return {
        "battery_mwh": energy_mwh,
        "always_on_power_mw": always_on_mw,
        "gated_power_mw": gated_mw,
        "always_on_runtime_min": always_on_min,
        "gated_runtime_min": gated_min,
        "runtime_multiplier_x": gated_min / always_on_min,
        "always_on_within_thermal": always_on_mw <= t_cap,
        "gated_within_thermal": gated_mw <= t_cap,
    }
