"""Chapter 16 backward-compatible facade re-exporting all 4 thematic core sub-modules.

Textbook anchor: Chapter 16 (§16.1–§16.5, Eq. 16-1 through Eq. 16-29).

The original 1,658-line monolith has been cleanly decomposed into four cohesive modules:
  1. ``adversarial_pgd.py``       — §16.1 PGD attacks, SNR/ASR trade-off, VoiceJailbreak & AudioGuard
  2. ``spoof_tdcf_hysteresis.py`` — §16.2 & §16.4.2 EER, min-tDCF, TFL IoU/F1, hysteresis FSM & Platt/ECE
  3. ``latent_watermarks.py``     — §16.3.1–16.3.3 & §16.4.1 spread-spectrum, RVQ washout, latent & Redwing WM
  4. ``privacy_fingerprint.py``   — §16.3.4 & §16.5 PeakNetFP triads, McAdams anonymization & 2026-12 compliance

Importing any public or helper symbol from ``watermark_forgery_toy`` remains 100% compatible.
"""
from __future__ import annotations

from codes.chapters.ch16.core.adversarial_pgd import (
    compute_segmental_snr_db,
    compute_snr_db,
    dual_layer_guardrail_eval,
    evaluate_snr_asr_tradeoff,
    pgd_acoustic_attack,
    simulate_voice_jailbreak_and_injection,
)
from codes.chapters.ch16.core.latent_watermarks import (
    _bandlimited_pn_matrix,
    _build_codec_basis,
    _build_trained_rvq_codebooks,
    _local_energy_envelope,
    codec_latent_watermark_embed_and_detect,
    redwing_graph_laplacian_watermark,
    simulate_neural_codec_reencode,
    spread_spectrum_detect,
    spread_spectrum_embed,
    watermark_capacity_and_pvalue,
)
from codes.chapters.ch16.core.privacy_fingerprint import (
    _levinson_durbin,
    _speaker_mel_profile,
    audit_global_audio_compliance,
    build_peak_landmark_hashes,
    evaluate_fingerprint_retrieval,
    evaluate_mcadams_privacy_utility_curve,
    extract_spectral_peaks,
    mcadams_anonymize,
    time_stretch_signal,
)
from codes.chapters.ch16.core.spoof_tdcf_hysteresis import (
    _platt_calibrate_probs,
    compute_ece,
    compute_min_tdcf,
    compute_roc_eer,
    compute_tfl_metrics,
    extract_segments_from_mask,
    hysteresis_fsm_localize,
    simulate_partial_spoof_cross_domain_collapse,
)

__all__ = [
    "audit_global_audio_compliance",
    "build_peak_landmark_hashes",
    "codec_latent_watermark_embed_and_detect",
    "compute_ece",
    "compute_min_tdcf",
    "compute_roc_eer",
    "compute_segmental_snr_db",
    "compute_snr_db",
    "compute_tfl_metrics",
    "dual_layer_guardrail_eval",
    "evaluate_fingerprint_retrieval",
    "evaluate_mcadams_privacy_utility_curve",
    "evaluate_snr_asr_tradeoff",
    "extract_segments_from_mask",
    "extract_spectral_peaks",
    "hysteresis_fsm_localize",
    "mcadams_anonymize",
    "pgd_acoustic_attack",
    "redwing_graph_laplacian_watermark",
    "simulate_neural_codec_reencode",
    "simulate_partial_spoof_cross_domain_collapse",
    "simulate_voice_jailbreak_and_injection",
    "spread_spectrum_detect",
    "spread_spectrum_embed",
    "time_stretch_signal",
    "watermark_capacity_and_pvalue",
]
