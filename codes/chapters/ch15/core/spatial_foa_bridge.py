"""Backward-compatible facade for Chapter 15 spatial-array & generative-SE bridge kernels.

Monolith decomposition (zero numerical changes):
    - ``beamforming_oa.py``   : §15.1–§15.2 ULA DSB/MVDR vs. codec phase, Iwamoto OPD, OA, Gen-SE & Miipher-2
    - ``foa_ambix_so3.py``    : §15.3.1–§15.3.2 & §15.4.1 AmbiX FOA, active intensity DOA, SO(3) Wigner-D & binaural
    - ``hearing_aid_comb.py`` : §15.3.3, §15.4.2–§15.4.3, §15.5.1 SING, <5 ms comb wall, Semantic Hearing & selector

All previously exported symbols and internal helpers remain directly importable from this module.
"""
from __future__ import annotations

from .beamforming_oa import (
    _beamformer_sinr_db,
    _viterbi_decode,
    ab_sdr_db,
    compare_generative_se_hallucination,
    compute_miipher2_corpus_budget,
    evaluate_oa_sweep,
    iwamoto_opd_decompose,
    observation_adding_mix,
    simulate_ula_beamforming_vs_codec_phase,
    ula_delay_and_sum_weights,
    ula_mvdr_weights,
    ula_steering_vector,
)
from .foa_ambix_so3 import (
    _P_ACN,
    _apply_fractional_delay_and_head_shadow,
    _stft_multichannel,
    angular_error_deg,
    check_so3_foa_equivariance,
    decode_foa_to_binaural,
    encode_foa_ambix,
    evaluate_foa_mono_and_phase_collapse,
    foa_active_intensity_doa,
    foa_ambix_rotation_matrix,
    foa_diffuseness,
    rotate_foa_ambix,
    so3_rotation_matrix,
    unit_direction_vector,
    woodworth_itd_seconds,
)
from .hearing_aid_comb import (
    comb_filter_metrics,
    comb_filter_response,
    evaluate_semantic_hearing_binaural_cues,
    evaluate_sing_monaural_microstructure,
    select_frontend_omni_stack,
    sing_microstructure_magnitude,
)

__all__ = [
    "_P_ACN",
    "_apply_fractional_delay_and_head_shadow",
    "_beamformer_sinr_db",
    "_stft_multichannel",
    "_viterbi_decode",
    "ab_sdr_db",
    "angular_error_deg",
    "check_so3_foa_equivariance",
    "comb_filter_metrics",
    "comb_filter_response",
    "compare_generative_se_hallucination",
    "compute_miipher2_corpus_budget",
    "decode_foa_to_binaural",
    "encode_foa_ambix",
    "evaluate_foa_mono_and_phase_collapse",
    "evaluate_oa_sweep",
    "evaluate_semantic_hearing_binaural_cues",
    "evaluate_sing_monaural_microstructure",
    "foa_active_intensity_doa",
    "foa_ambix_rotation_matrix",
    "foa_diffuseness",
    "iwamoto_opd_decompose",
    "observation_adding_mix",
    "rotate_foa_ambix",
    "select_frontend_omni_stack",
    "simulate_ula_beamforming_vs_codec_phase",
    "sing_microstructure_magnitude",
    "so3_rotation_matrix",
    "ula_delay_and_sum_weights",
    "ula_mvdr_weights",
    "ula_steering_vector",
    "unit_direction_vector",
    "woodworth_itd_seconds",
]
