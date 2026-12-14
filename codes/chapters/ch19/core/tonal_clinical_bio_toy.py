"""Chapter 19 backward-compatible facade re-exporting all 3 thematic core sub-modules.

Textbook anchor: Chapter 19 (§19.1–§19.3, Eq. 19-1 through Eq. 19-15; tonal/code-switching helpers migrated to Ch 3 §3.3.4 / Ch 5 §5.2.5).

The original 1,184-line monolith has been cleanly decomposed into three cohesive modules:
  1. ``tonal_codeswitch.py``             — Ch 3 §3.3.4 / Ch 5 §5.2.5 Mandarin f_0 contours, ToneUnit FSQ, K-means collapse & code-switching (migrated from legacy §19.1)
  2. ``clinical_stutter_respiratory.py`` — §19.1 ROC-AUC/pAUC, stuttering VAD, VSA/FCR, cough/wheeze & device confounding
  3. ``neuro_bio_industrial.py``         — §19.2–§19.3 ECoG BCI, SPARC AAI, Mel/aliasing, Perch 2.0, bearing BPFO & DCASE

Importing any public or helper symbol from ``tonal_clinical_bio_toy`` remains 100% compatible.
"""
from __future__ import annotations

from codes.chapters.ch19.core.clinical_stutter_respiratory import (
    analytical_vad_cutoff_prob,
    clinical_confounding_shortcut_sim,
    respiratory_acoustic_features,
    roc_auc_exact,
    stuttering_vad_cutoff_simulator,
    vowel_space_area_and_fcr,
    whisper_chunk_truncation_audit,
)
from codes.chapters.ch19.core.neuro_bio_industrial import (
    articulatory_inverse_mapping,
    articulatory_rate_comparison,
    bearing_bpfo_hz,
    dcase_domain_shift_anomaly_eval,
    ecog_streaming_latency_budget,
    envelope_spectrum_bpfo_probe,
    htk_hz_to_mel,
    mel_local_bandwidth_hz,
    nyquist_foldover_hz,
    perch_prototype_transfer_sim,
    synthesize_bearing_signal,
)
from codes.chapters.ch19.core.tonal_codeswitch import (
    _descriptors_to_contour_st,
    _deterministic_kmeans,
    code_switching_fertility_and_lid_drift,
    fsq_quantize_vector,
    hz_to_semitones,
    mandarin_four_tone_f0_contours,
    semitones_to_hz,
    simulate_tonal_quantization_collapse,
)

__all__ = [
    "analytical_vad_cutoff_prob",
    "articulatory_inverse_mapping",
    "articulatory_rate_comparison",
    "bearing_bpfo_hz",
    "clinical_confounding_shortcut_sim",
    "code_switching_fertility_and_lid_drift",
    "dcase_domain_shift_anomaly_eval",
    "ecog_streaming_latency_budget",
    "envelope_spectrum_bpfo_probe",
    "fsq_quantize_vector",
    "htk_hz_to_mel",
    "hz_to_semitones",
    "mandarin_four_tone_f0_contours",
    "mel_local_bandwidth_hz",
    "nyquist_foldover_hz",
    "perch_prototype_transfer_sim",
    "respiratory_acoustic_features",
    "roc_auc_exact",
    "semitones_to_hz",
    "simulate_tonal_quantization_collapse",
    "stuttering_vad_cutoff_simulator",
    "synthesize_bearing_signal",
    "vowel_space_area_and_fcr",
    "whisper_chunk_truncation_audit",
]
