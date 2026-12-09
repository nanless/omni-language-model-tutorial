"""Chapter 17 backward-compatible facade re-exporting all 3 thematic core sub-modules.

Textbook anchor: Chapter 17 (§17.1–§17.5, Eq. 17-1 through Eq. 17-22).

The original 1,003-line monolith has been cleanly decomposed into three cohesive modules:
  1. ``multiclock_sync.py``  — §17.1.1 & §17.2.1 EBU R37 / ITU-R BT.1359-1, SyncNet LSE-D/C, PTS mux & clock resampling
  2. ``avatar_rendering.py`` — §17.2.2–17.2.4 & §17.3 Dual-Anchor drift, barge-in cross-fade, dyadic nod, ASD & AV-ASR
  3. ``gui_and_audiovla.py`` — §17.4 & §17.5 adaptive vision, Voice-to-GUI rollback, contact acoustics, VoiceGuard, SocialVLA & glasses

Importing any public or helper symbol from ``multiclock_avatar_vla`` remains 100% compatible.
"""
from __future__ import annotations

from codes.chapters.ch17.core.avatar_rendering import (
    av_asd_fusion_score,
    av_asr_noise_resilience,
    barge_in_motion_crossfade,
    dual_anchor_drift_simulation,
    dyadic_listener_backchannel_response,
)
from codes.chapters.ch17.core.gui_and_audiovla import (
    adaptive_vision_token_budget,
    contact_acoustic_transient_detector,
    smart_glasses_edge_cloud_energy_budget,
    social_vla_failure_gateway,
    voice_gui_dispatch_and_rollback,
    voiceguard_brake_distance_budget,
)
from codes.chapters.ch17.core.multiclock_sync import (
    _as_finite_array,
    _require_finite_scalar,
    audio_visual_mux_pts_plan,
    causal_linear_clock_resample,
    evaluate_lipsync_window,
    multiclock_schedule_timeline,
    syncnet_lse_metrics,
)

__all__ = [
    "adaptive_vision_token_budget",
    "audio_visual_mux_pts_plan",
    "av_asd_fusion_score",
    "av_asr_noise_resilience",
    "barge_in_motion_crossfade",
    "causal_linear_clock_resample",
    "contact_acoustic_transient_detector",
    "dual_anchor_drift_simulation",
    "dyadic_listener_backchannel_response",
    "evaluate_lipsync_window",
    "multiclock_schedule_timeline",
    "smart_glasses_edge_cloud_energy_budget",
    "social_vla_failure_gateway",
    "syncnet_lse_metrics",
    "voice_gui_dispatch_and_rollback",
    "voiceguard_brake_distance_budget",
]
