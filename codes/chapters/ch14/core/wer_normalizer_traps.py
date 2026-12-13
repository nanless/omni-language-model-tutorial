"""Backward-compatible facade for Chapter 14 zero-GPU evaluation & selection kernels.

Monolith decomposition (zero numerical changes):
    - ``text_normalization.py``  : §14.3.1–§14.3.2 Levenshtein WER/CER/MER/cpWER & normalizer traps
    - ``proxy_mos_metrics.py``   : §14.2.2, §14.3.3, §14.7.2 SIM-o/r, MOS/CMOS, UTMOS/TTSDS2, DEAF/AudioJudge
    - ``streaming_arena_fad.py`` : §14.2.2, §14.4.5, §14.7.1, §14.7.3 pass^k, RTF, Bradley-Terry MLE, FAD_inf
    - ``license_and_selection.py``: §14.5–§14.6 Four-layer license gate & hard-constraint Pareto selector

All previously exported symbols and internal helpers remain directly importable from this module.
"""
from __future__ import annotations

from .license_and_selection import (
    DEFAULT_LICENSE_CATALOG,
    _NON_COMMERCIAL_RE,
    _STRONG_COPYLEFT_RE,
    _VERIFIED_PERMISSIVE_TAGS,
    _audit_single_layer,
    build_selection_scenarios,
    evaluate_four_layer_license,
    pareto_frontier_select,
)
from .proxy_mos_metrics import (
    _average_ranks,
    _unit_rows,
    deaf_and_order_bias_audit,
    kendall_tau_a,
    proxy_calibration_and_ceiling_audit,
    simulate_cross_panel_mos_shift,
    simulate_sim_o_vs_sim_r,
    spearman_rank_corr,
)
from .streaming_arena_fad import (
    bradley_terry_bootstrap_ci,
    bradley_terry_elo,
    bradley_terry_loglik_and_grad,
    compute_fad_psd_safe,
    fad_inf_extrapolation,
    fit_bradley_terry_mle,
    mean_pass_power_k,
    pass_power_k,
    streaming_rtf_and_latency_audit,
)
from .text_normalization import (
    _CJK_CHAR_RE,
    _CONTRACTION_MAP,
    _MER_TOKEN_RE,
    _SMALL_NUMS,
    _TENS_NUMS,
    _UK_TO_US_MAP,
    _apply_normalizer,
    _convert_english_number_words,
    basic_normalize,
    compute_cer,
    compute_cpwer,
    compute_mer,
    compute_wer,
    evaluate_normalizer_bias_suite,
    levenshtein_align,
    tokenize_cer,
    tokenize_mer,
    tokenize_wer,
    whisper_cjk_unsafe_normalize,
    whisper_style_normalize,
)

__all__ = [
    "DEFAULT_LICENSE_CATALOG",
    "_CJK_CHAR_RE",
    "_CONTRACTION_MAP",
    "_MER_TOKEN_RE",
    "_NON_COMMERCIAL_RE",
    "_SMALL_NUMS",
    "_STRONG_COPYLEFT_RE",
    "_TENS_NUMS",
    "_UK_TO_US_MAP",
    "_VERIFIED_PERMISSIVE_TAGS",
    "_apply_normalizer",
    "_audit_single_layer",
    "_average_ranks",
    "_convert_english_number_words",
    "_unit_rows",
    "basic_normalize",
    "bradley_terry_bootstrap_ci",
    "bradley_terry_elo",
    "bradley_terry_loglik_and_grad",
    "build_selection_scenarios",
    "compute_cer",
    "compute_cpwer",
    "compute_fad_psd_safe",
    "compute_mer",
    "compute_wer",
    "deaf_and_order_bias_audit",
    "evaluate_four_layer_license",
    "evaluate_normalizer_bias_suite",
    "fad_inf_extrapolation",
    "fit_bradley_terry_mle",
    "kendall_tau_a",
    "levenshtein_align",
    "pareto_frontier_select",
    "mean_pass_power_k",
    "pass_power_k",
    "proxy_calibration_and_ceiling_audit",
    "simulate_cross_panel_mos_shift",
    "simulate_sim_o_vs_sim_r",
    "spearman_rank_corr",
    "streaming_rtf_and_latency_audit",
    "tokenize_cer",
    "tokenize_mer",
    "tokenize_wer",
    "whisper_cjk_unsafe_normalize",
    "whisper_style_normalize",
]
