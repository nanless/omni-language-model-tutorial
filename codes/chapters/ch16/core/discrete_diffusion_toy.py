"""Backward-compatible facade for Chapter 16 continuous-latent & discrete-diffusion kernels.

Monolith decomposition (zero numerical changes):
    - ``continuous_ar_vae.py``   : §16.1–§16.2 Gaussian AR NLL, MELLE, sigma-VAE, VibeVoice, CALM/LSD, VoxCPM2
    - ``absorbing_mdlm_block.py``: §16.3.1–§16.3.2 & §16.4.1 Absorbing schedules, 2-token ELBO, unmasking, LLaDA-TTS, Block Diff
    - ``vrpo_antithetic.py``     : §16.3.3 VRPO discrete-diffusion DPO-ELBO loss, gradients & antithetic audit

All previously exported symbols and internal helpers remain directly importable from this module.
"""
from __future__ import annotations

from .absorbing_mdlm_block import (
    _coupled_bidirectional_logits,
    absorbing_forward_corrupt,
    absorbing_mask_schedule,
    block_diffusion_streaming_metrics,
    discrete_diffusion_iterative_unmask,
    exact_vs_elbo_toy_mdm,
    llada_tts_edit_span_mask,
)
from .continuous_ar_vae import (
    _lsd_instantaneous_velocity,
    _lsd_rotational_flow_map,
    asymmetric_vae_bandwidth_calculator,
    continuous_ar_exposure_bias_rollout,
    discrete_vs_continuous_capacity_budget,
    gaussian_ar_nll_and_kl,
    lsd_flow_map_vs_cfm,
    melle_composite_loss,
    sigma_vae_encode,
    vibevoice_stride_and_horizon,
    voxcpm_fsq_quantize_ste,
)
from .vrpo_antithetic import (
    _log_softmax,
    _sigmoid,
    vrpo_elbo_dpo_loss_and_grad,
    vrpo_variance_reduction_audit,
)

__all__ = [
    "_coupled_bidirectional_logits",
    "_log_softmax",
    "_lsd_instantaneous_velocity",
    "_lsd_rotational_flow_map",
    "_sigmoid",
    "absorbing_forward_corrupt",
    "absorbing_mask_schedule",
    "asymmetric_vae_bandwidth_calculator",
    "block_diffusion_streaming_metrics",
    "continuous_ar_exposure_bias_rollout",
    "discrete_diffusion_iterative_unmask",
    "discrete_vs_continuous_capacity_budget",
    "exact_vs_elbo_toy_mdm",
    "gaussian_ar_nll_and_kl",
    "llada_tts_edit_span_mask",
    "lsd_flow_map_vs_cfm",
    "melle_composite_loss",
    "sigma_vae_encode",
    "vibevoice_stride_and_horizon",
    "voxcpm_fsq_quantize_ste",
    "vrpo_elbo_dpo_loss_and_grad",
    "vrpo_variance_reduction_audit",
]
