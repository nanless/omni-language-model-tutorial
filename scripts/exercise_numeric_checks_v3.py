#!/usr/bin/env python3
"""Independent non-circular checkpoints for all 164 v3.0 isolated exercises.

Each key in ``V3_CASES`` corresponds 1:1 to a ``V3-EXX-YY`` ``ExerciseSpec`` in
``codes/kernels/exercises/vol{1..6}_v3_exercises.py`` (41+38+14+25+42+4 = 164).
Expected values are derived independently from closed-form Python arithmetic,
exact conservation/orthogonality invariants, or authoritative on-disk SSOT
manifests — never by copying runtime outputs back into expectations.

Usage:
    .venv/bin/python scripts/exercise_numeric_checks_v3.py --check
    .venv/bin/python scripts/exercise_numeric_checks_v3.py --check --id V3-E02-09
"""
from __future__ import annotations

import argparse
import importlib
import json
import math
from math import comb, cos, exp, log, log2, log10, pi, sin, sqrt
from pathlib import Path
import re
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.exercise_numeric_checks import Case, boundary, calc, matches, sample

V3_SUITE_MODULES: tuple[str, ...] = (
    "codes.kernels.exercises.vol1_v3_exercises",
    "codes.kernels.exercises.vol2_v3_exercises",
    "codes.kernels.exercises.vol3_v3_exercises",
    "codes.kernels.exercises.vol4_v3_exercises",
    "codes.kernels.exercises.vol5_v3_exercises",
    "codes.kernels.exercises.vol6_v3_exercises",
)


def _ssot_dataset_benchmark_counts() -> dict[str, int]:
    """Read authoritative active dataset/benchmark counts directly from SSOT JSON."""
    path = ROOT / "schema" / "datasets_benchmarks_ssot.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    corpora = [c for c in data["corpora"] if c.get("active") is True]
    benchmarks = [b for b in data["benchmarks"] if b.get("active") is True]
    tombstones = [b for b in data["benchmarks"] if b.get("status") == "retracted_tombstone"]
    track_counts: dict[int, int] = {}
    for b in benchmarks:
        raw_t = b.get("track")
        if isinstance(raw_t, int):
            t_num = raw_t
        elif isinstance(raw_t, str):
            m = re.match(r"^track_(\d+)_", raw_t.strip())
            t_num = int(m.group(1)) if m else None
        else:
            t_num = None
        if t_num is not None:
            track_counts[t_num] = track_counts.get(t_num, 0) + 1
    lights = {"green": 0, "yellow": 0, "red": 0}
    for c in corpora:
        lt = str(c.get("license_traffic_light") or "").strip().lower()
        if lt in lights:
            lights[lt] += 1
    return {
        "corpora_active": len(corpora),
        "benchmarks_active": len(benchmarks),
        "tombstone_count": len(tombstones),
        "active_total": len(corpora) + len(benchmarks),
        "green": lights["green"],
        "yellow": lights["yellow"],
        "red": lights["red"],
        "t1": track_counts.get(1, 0),
        "t2": track_counts.get(2, 0),
        "t3": track_counts.get(3, 0),
        "t4": track_counts.get(4, 0),
        "t5": track_counts.get(5, 0),
        "t6": track_counts.get(6, 0),
        "t7": track_counts.get(7, 0),
    }


_SSOT = _ssot_dataset_benchmark_counts()

# Independent closed-form helpers for specific worked problems
_P_SED = [0.9] + [0.1] * 9
_EXP_SED = [exp(p) for p in _P_SED]
_GIB = float(1024**3)
_P_K3_0, _P_K3_1 = 0.75, 0.25
_Q_K3_0, _Q_K3_1 = 0.5, 0.5
# Reverse KL d/dz_0 [p0*log(p0/q0) + p1*log(p1/q1)] = p0*p1*(log(p0/q0) - log(p1/q1))
_REV_KL_GRAD_Z0 = _P_K3_0 * _P_K3_1 * (log(_P_K3_0 / _Q_K3_0) - log(_P_K3_1 / _Q_K3_1))
# Forward KL d/dz_0 [q0*log(q0/p0) + q1*log(q1/p1)] = p0 - q0
_FWD_KL_GRAD_Z0 = _P_K3_0 - _Q_K3_0
# Sway sampling monotone ceiling: s_max = 1 / (pi/2 - 1)
_SWAY_S_MAX = 1.0 / (pi / 2.0 - 1.0)
# V3-E09-11 PSE enrollment cosine gating (enroll=(0.8,0.6,0,0), tau=0.45, k=12)
_PSE_COS_T = (0.8 * 0.84 + 0.6 * 0.5425864) / sqrt(0.84**2 + 0.5425864**2)
_PSE_COS_I = (0.8 * (-0.1) + 0.6 * 0.2) / sqrt((-0.1) ** 2 + 0.2**2 + 0.9746794**2)
_PSE_GATE_T = 1.0 / (1.0 + exp(-12.0 * (_PSE_COS_T - 0.45)))
_PSE_GATE_I = 1.0 / (1.0 + exp(-12.0 * (_PSE_COS_I - 0.45)))
_PSE_SIR_GAIN_DB = 20.0 * log10(_PSE_GATE_T / _PSE_GATE_I)
# 3D TMRoPE contiguous (Qwen2.5 25 Hz tick, section [16,24,24], max t-channel 15)
# vs interleaved (12.5 Hz and 13 Hz ticks, max t-channel 63)
_TMROPE_CONTIG_S = (2.0 * pi * (1e6 ** (2 * 15 / 128))) / 25.0
_TMROPE_INTER_12P5_H = (2.0 * pi * (1e6 ** (2 * 63 / 128))) / 12.5 / 3600.0
_TMROPE_INTER_13_H = (2.0 * pi * (1e6 ** (2 * 63 / 128))) / 13.0 / 3600.0

# ---------------------------------------------------------------------------
# All 164 V3_CASES (Vol.1: 41, Vol.2: 38, Vol.3: 14, Vol.4: 25, Vol.5: 42, Vol.6: 4)
# ---------------------------------------------------------------------------

V3_CASES: dict[str, Case] = {
    # =========================================================================
    # Vol.1 (41 exercises: Ch02-Ch09)
    # =========================================================================
    "V3-E02-07": calc(
        riff_header_bytes=44,
        asr_16k_mono_bps=16000 * 16 * 1,
        studio_48k_stereo_bps=48000 * 24 * 2,
        asr_10s_total_bytes=44 + 16000 * 2 * 10,
        studio_10s_total_bytes=44 + 48000 * 3 * 2 * 10,
        studio_to_asr_ratio=(48000 * 24 * 2) / (16000 * 16 * 1),
        header_overhead_pct_10s=100.0 * 44 / (44 + 320000),
        atol=1e-4,
    ),
    "V3-E02-08": calc(
        opus_frame_ms=20.0,
        opus_lookahead_ms=2.5,
        opus_algo_delay_ms=20.0 + 2.5,
        mp3_frame_ms=1000.0 * 1152 / 44100,
        mp3_encoder_delay_ms=1000.0 * 576 / 44100,
        mp3_min_algo_delay_ms=1000.0 * (1152 + 576) / 44100,
        mp3_to_opus_delay_ratio=(1000.0 * 1728 / 44100) / 22.5,
        opus_under_25ms_budget=True,
        atol=1e-3,
    ),
    "V3-E02-09": calc(
        sro_ppm=1e6 * (48003 - 48000) / 48000,
        drift_samples_3min_48k=3.0 * 180.0,
        drift_ms_3min=1000.0 * (3.0 * 180.0) / 48000.0,
        drift_taps_3min_16k=(3.0 * 180.0) * (16000.0 / 48000.0),
        aec_filter_taps=128,
        exceeds_aec_filter=True,
    ),
    "V3-E02-10": calc(
        n4_h1_periodic_sq_mean=sum(sin(pi * k / 4) ** 4 for k in range(4)),
        n4_h1_periodic_sq_is_cola=True,
        n4_h2_periodic_sq_ripple=0.5,
        n4_h2_periodic_sq_is_cola=False,
        n16_h4_periodic_sq_ripple=0.0,
        stft_istft_max_abs_err=0.0,
        atol=1e-12,
    ),
    "V3-E02-11": calc(
        htk_400_dead_band_count=4,
        htk_400_dead_band_indices=[0, 3, 6, 13],
        slaney_400_dead_band_count=0,
        g711_lost_slaney_80mel=22,
        g711_lost_slaney_pct=100.0 * 22 / 80,
        g711_lost_htk_80mel=24,
        g711_lost_htk_pct=100.0 * 24 / 80,
        atol=1e-4,
    ),
    "V3-E02-12": calc(
        yin_square_p4_cmndf_at_4=0.0,
        lpc_ar1_a1=-2.0 / 4.0,
        lpc_ar1_k1=-2.0 / 4.0,
        lpc_ar1_E1=4.0 * (1.0 - (2.0 / 4.0) ** 2),
        dct_ortho_max_err=0.0,
        atol=1e-12,
    ),
    "V3-E03-07": boundary(
        valid_log_passed=True,
        valid_illegal_edges=0,
        corrupt_illegal_edges=2,
        corrupt_non_monotonic_ts=1,
        corrupt_log_rejected=True,
    ),
    "V3-E03-08": calc(
        sample_rate_hz=16000,
        preroll_ms=300.0,
        preroll_samples=int(16000 * 0.3),
        preroll_frames_20ms=int(300 // 20),
        onset_retention_with_preroll_pct=100.0,
    ),
    "V3-E03-09": calc(
        wiener_gain_xi3=3.0 / (1.0 + 3.0),
        wiener_gain_xi1=1.0 / (1.0 + 1.0),
        wiener_gain_xi025=0.25 / (1.0 + 0.25),
        wiener_reduces_musical_noise=True,
    ),
    "V3-E03-10": boundary(
        worked_12frame_segments=[[2, 8]],
        worked_12frame_segment_count=1,
        demo_spike_rejected=True,
        demo_pause_bridged=True,
    ),
    "V3-E03-11": boundary(
        erle_alarm_threshold_db=12.0,
        alarm_triggered_count=2,
    ),
    "V3-E03-12": calc(
        eval_hours=2.0,
        frr_monotone_non_decreasing=True,
        fa_monotone_non_increasing=True,
        operating_points__0__fa_per_hour=5 / 2.0,
        operating_points__1__fa_per_hour=3 / 2.0,
        operating_points__2__fa_per_hour=0.0,
    ),
    "V3-E04-08": calc(
        adapter_count=5,
        min_token_hz=10.0,
        max_token_hz=25.0,
    ),
    "V3-E04-09": calc(
        t6_mask_density=20 / 36,
        t6_max_abs_diff=0.0,
        t6_exact_parity=True,
        t6_kv_ring_capacity=2,
        demo_max_abs_diff_cr0=0.0,
        demo_max_abs_diff_cr2=0.0,
        atol=1e-5,
    ),
    "V3-E04-10": calc(
        biasnorm_out=[2.0, 2.0],
        biasnorm_coscale_err=0.0,
        swooshr_at_zero=0.0,
        swooshr_neg_asymptotic_slope=-0.08,
        no_dead_neurons=True,
        atol=1e-9,
    ),
    "V3-E04-11": calc(
        mel_frames_30s=30 * 100,
        qwen2_rate_hz=100.0 / 4,
        qwen3_rate_hz=100.0 / 8,
        qwen35_rate_hz=100.0 / 16,
        tokens_30s_qwen3=3000 // 8,
        tokens_30s_qwen35=3000 // 16,
        attn_quad_savings_q3_to_q35=(375 / 187) ** 2,
        attn_quad_savings_q2_to_q35=(750 / 187) ** 2,
        atol=1e-6,
    ),
    "V3-E05-08": calc(
        v_codebook=4,
        loss_uniform=1.0 - exp(log(4)) / 4.0,
        loss_half_collapse=1.0 - exp(log(2)) / 4.0,
        loss_full_collapse=1.0 - exp(0.0) / 4.0,
        strictly_monotone_collapse=True,
        atol=1e-9,
    ),
    "V3-E05-09": boundary(
        n_frames=16,
        codebook_size=32,
        mismatch_10x_scale=0,
        mismatch_001x_scale=0,
        exact_scale_invariant=True,
    ),
    "V3-E05-10": calc(
        mel_bins=64,
        patch_hz=100.0 / 4,
        total_patch_frames_10s=10 * 25,
        visible_frames_75pct_mask=int(250 * 0.25),
        masked_frames_75pct_mask=250 - int(250 * 0.25),
        encoder_attn_speedup=(250 / 62) ** 2,
        atol=1e-3,
    ),
    "V3-E05-11": calc(
        clones_m=16,
        teacher_amortization_factor=16.0,
        naive_m1_teacher_share=1.0 / (1.0 + 0.2),
        eat_m16_teacher_share=1.0 / (1.0 + 16.0 * 0.2),
        amortized_teacher_cost_per_clone=1.0 / 16.0,
        atol=1e-4,
    ),
    "V3-E06-09": calc(
        ctc_z=3.0 / 4.0,
        ctc_gamma_t1_a=2.0 / 3.0,
        ctc_grad_t1_a=0.5 - 2.0 / 3.0,
        ctc_grad_abs_err=0.0,
        beam_greedy_prefix=[],
        beam_top_prefix=[1],
        beam_top_prob=0.56,
        atol=1e-9,
    ),
    "V3-E06-10": calc(
        pure_asr_winner="y1",
        shallow_fusion_score_y1=-1.5 + 0.5 * (-5.0),
        shallow_fusion_score_y2=-3.5 + 0.5 * (-1.0),
        balanced_ilme_winner="y2",
        balanced_score_y1=-1.5 - 0.5 * (-1.0) + 0.5 * (-5.0),
        balanced_score_y2=-3.5 - 0.5 * (-5.0) + 0.5 * (-1.0),
        over_sub_winner="y3",
        over_sub_score_y3=-5.0 - 1.0 * (-10.0) + 0.5 * (-4.0),
        over_sub_alarm=True,
        atol=1e-6,
    ),
    "V3-E06-11": calc(
        tdt_non_blank_probs=[0.5, 0.375, 0.125],
        tdt_blank_renorm_probs=[0.0, 0.375 / 0.5, 0.125 / 0.5],
        tdt_blank_forbids_d0=True,
        pruned_rnnt_compute_ratio=50 / 80,
        pruned_rnnt_eval_nodes=50,
        tdt_skip_steps_saved=4,
        atol=1e-9,
    ),
    "V3-E06-12": calc(
        window1_next_seek_42s=int(26.50 * 100),
        total_windows_42s=2,
        repetition_cr_exceeds_2_4=True,
        fallback_attempts=4,
        condition_cutoff_triggered=True,
        zero_delta_guard_next_seek=3000,
    ),
    "V3-E07-05": calc(
        encoder_layers=32,
        decoder_layers=4,
        d_model=1280,
        num_mel_bins=128,
        vocab_size=51866,
        decoder_layer_compression_vs_v3=32 / 4,
    ),
    "V3-E07-06": calc(
        durations=[0, 1, 2, 3, 4],
        max_duration_skip=4,
        vocab_size=8193,
        encoder_layers=24,
        num_mel_bins=128,
        has_zero_duration_for_nonblank=True,
    ),
    "V3-E07-07": calc(
        audio_encoder_layers=24,
        audio_d_model=1024,
        audio_output_dim=2048,
        llm_hidden_size=2048,
        llm_layers=28,
        llm_gqa_ratio=2,
        vocab_size=151936,
        supported_language_count=30,
    ),
    "V3-E07-08": calc(
        default_num_delay_tokens=6,
        downsample_factor=4,
        audio_length_per_tok=8,
        ms_per_audio_token=8 * 10.0,
        default_streaming_delay_ms=6 * 80.0,
        audio_token_rate_hz=1000.0 / 80.0,
    ),
    "V3-E07-09": boundary(
        sensevoice_num_blocks=50,
        sensevoice_tp_blocks=20,
        all_json_specimens_128mel=True,
    ),
    "V3-E07-10": calc(
        step_ms=80.0,
        delay_ms_grid=[240.0, 480.0, 960.0],
        delay_token_steps=[240 // 80, 480 // 80, 960 // 80],
        distinct_delay_embeddings=True,
    ),
    "V3-E07-11": calc(
        nar_decode_steps=1,
        encoder_ms=18.0,
        per_decode_step_ms=6.0,
    ),
    "V3-E07-12": calc(
        total_candidates=10,
        pareto_count=5,
        dominated_count=10 - 5,
        pareto_frontier=[
            "sensevoice_small",
            "parakeet_tdt_0_6b",
            "fastconformer_ctc",
            "qwen3_asr_1_7b",
            "canary_1b",
        ],
    ),
    "V3-E08-08": calc(
        taxonomy_size=14,
        total_samples=6,
        total_classified=6,
        conservation_exact=True,
        active_error_classes=5,
        top_error_class="entity_oov",
        entity_oov_count=2,
    ),
    "V3-E08-09": boundary(
        expected_digit_count=11,
        safe_itn_output="13800138000",
        safe_itn_passed=True,
        corrupt_itn_rejected=True,
    ),
    "V3-E08-10": calc(
        anchor_p_final_hotword=0.455,
        anchor_vocab_prob_sum=1.0,
        g14_active_base_argmax=5,
        g14_active_final_argmax=1,
        g14_active_prob_sum=1.0,
        g14_oob_escape_preserves_base=True,
        atol=1e-9,
    ),
    "V3-E08-11": calc(
        aa_state_path=[0, 1, 2, 3],
        aa_best_score=-4.0,
        aa_token_path=[0, 1, 0, 1],
        repeat_aa_score=-7.0,
        distinct_ab_score=-3.0,
        distinct_allows_blank_skip=True,
    ),
    "V3-E08-12": calc(
        src_len=10,
        tgt_len=10,
        al_wait_1=1.0,
        al_wait_3=3.0,
        al_wait_5=5.0,
        al_strictly_increases_with_k=True,
    ),
    "V3-E09-09": calc(
        eer_percent=25.0,
        dcf_at_eer=1.25,
        min_dcf=0.25,
        min_dcf_threshold=0.55,
        as_norm_score=3.5,
        aam_loss_increases_with_margin=True,
    ),
    "V3-E09-10": calc(
        powerset_num_classes=1 + comb(3, 1) + comb(3, 2),
        cpwer_swapped_2spk=1 / 4,
        cpwer_errors=1,
        cpwer_ref_words=4,
        der_4s_overlap=3 / 4,
        der_miss_4s=1.0,
        der_fa_4s=1.0,
        der_confusion_4s=1.0,
    ),
    "V3-E09-11": calc(
        cos_target=_PSE_COS_T,
        cos_interferer=_PSE_COS_I,
        gate_target=_PSE_GATE_T,
        gate_interferer=_PSE_GATE_I,
        sir_gain_db=_PSE_SIR_GAIN_DB,
        target_preserved_over_95pct=True,
        atol=1e-4,
    ),
    "V3-E09-12": calc(
        alpha_init=0.0,
        tanh_alpha_init=0.0,
        sech2_grad_init=1.0,
        initial_audio_equiv_err=0.0,
        nonzero_visual_gradient=True,
        yaml_backbone="large-v2",
        yaml_audio_max_length_samples=15 * 16000,
    ),

    # =========================================================================
    # Vol.2 (38 exercises: Ch10-Ch16)
    # =========================================================================
    "V3-E10-08": calc(
        n_bins=7 * 12,
        bins_per_octave=12,
        semitone_ratio=2.0 ** (1.0 / 12.0),
        max_ratio_err=0.0,
        q_factor=1.0 / (2.0 ** (1.0 / 12.0) - 1.0),
        atol=1e-3,
    ),
    "V3-E10-09": boundary(
        probe_count=5,
        blind_threshold_pp=10.0,
        blind_spot_count=3,
        blind_spots=["temporal_reversal", "spatial_azimuth", "micro_transient"],
    ),
    "V3-E10-10": calc(
        mean_pool_reversal_cosine=1.0,
        mean_pool_is_order_blind=True,
        pos_pool_distinguishes_order=True,
        atol=1e-9,
    ),
    "V3-E10-11": calc(
        mean_pool=sum(_P_SED) / len(_P_SED),
        linear_softmax_pool=sum(p * p for p in _P_SED) / sum(_P_SED),
        exp_softmax_pool=sum(p * w for p, w in zip(_P_SED, _EXP_SED)) / sum(_EXP_SED),
        max_pool=max(_P_SED),
        ordering_valid=True,
        atol=1e-9,
    ),
    "V3-E11-06": calc(
        dimension_count=4,
        total_bits=8.0,
        preserved_bits=0.35,
        text_only_retention_pct=100.0 * 0.35 / 8.0,
        text_only_destroyed_pct=100.0 * (1.0 - 0.35 / 8.0),
        majority_destroyed=True,
        atol=1e-4,
    ),
    "V3-E11-07": calc(
        mean_cognitive_voice_tax_pp=10.5,
        prosody_audio_advantage_pp=34.0,
        audio_beats_text_on_prosody=True,
    ),
    "V3-E11-08": calc(
        p_irony=0.25,
        h_y_bits=1.0,
        h_y_given_text_bits=-(0.25 * log2(0.25) + 0.75 * log2(0.75)),
        mi_y_text_bits=1.0 + 0.25 * log2(0.25) + 0.75 * log2(0.75),
        info_loss_pct=round(-100.0 * (0.25 * log2(0.25) + 0.75 * log2(0.75)), 2),
        atol=1e-4,
    ),
    "V3-E11-09": calc(
        raw_mean_gap_hz=100.0,
        z_male_mean=0.0,
        z_male_std=1.0,
        z_female_mean=0.0,
        z_female_std=1.0,
        cross_speaker_z_max_diff=0.0,
        physiological_bias_removed=True,
        atol=1e-9,
    ),
    "V3-E11-10": calc(
        track_count=4,
        clean_max_crosstalk=0.0,
        leaky_max_crosstalk=0.35,
        crosstalk_alarm_triggered=True,
    ),
    "V3-E12-09": calc(
        anchor_global_id=151936 + 3 * 2048 + 42,
        anchor_decoded=["audio", 3, 42],
        total_vocab_size=151936 + 8 * 2048,
        bbpe_exact_roundtrip=True,
        masked_softmax_max_inactive_prob=0.0,
        masked_softmax_active_sum=1.0,
        atol=1e-9,
    ),
    "V3-E12-10": calc(
        contiguous_max_wavelength_sec=_TMROPE_CONTIG_S,
        interleaved_max_wavelength_12p5hz_hours=_TMROPE_INTER_12P5_H,
        interleaved_max_wavelength_13hz_hours=_TMROPE_INTER_13_H,
        interleaved_max_temporal_channel=63,
        next_turn_start_pos=13,
        atol=1e-3,
    ),
    "V3-E12-11": calc(
        hand_s1=[12.4, 3.2],
        hand_s1_dot_k=12.4 * 0.6 + 3.2 * 0.8,
        wy_max_output_error=0.0,
        wy_max_state_error=0.0,
        wy_exact_parity=True,
        atol=1e-12,
    ),
    "V3-E12-12": calc(
        num_experts=4,
        exact_vision_loss=1.0,
        exact_text_loss=3.6,
        modality_balance_sum=1.0 + 3.6,
        exact_global_loss=1.026,
        global_masks_text_collapse=True,
        atol=1e-6,
    ),
    "V3-E13-06": calc(
        qwen25_mrope_section=[16, 24, 24],
        qwen3_mrope_section=[24, 20, 20],
        qwen25_interleaved=False,
        qwen3_interleaved=True,
        qwen3_thinker_experts=128,
        qwen3_thinker_active_experts=8,
        qwen25_aut_n_window=100,
        qwen3_aut_n_window=50,
    ),
    "V3-E13-07": calc(
        af3_audio_dim=1280,
        af3_text_dim=3584,
        q2a_audio_dim=1280,
        same_audio_encoder_dim=True,
        af3_max_position_embeddings=32768,
        q2a_max_position_embeddings=8192,
        af3_vocab_size=151672,
        q2a_vocab_size=156032,
    ),
    "V3-E13-08": calc(
        group_size=4,
        hidden_size=4096,
        vocab_size=151680,
        effective_llm_rate_hz_from_25hz=25.0 / 4,
        uses_local_transformer=True,
    ),
    "V3-E13-09": calc(
        model_count=3,
        fun_context_ratio_vs_step2=16.0,
        kimi_audio_output_vocab=16896,
    ),
    "V3-E13-10": calc(
        audio_slot_count=4,
        scatter_copy_max_err=0.0,
        text_preserve_max_err=0.0,
        stage_kv_lengths=[13, 19, 24, 32],
        final_kv_length=32,
    ),
    "V3-E13-11": calc(
        foa_channels=4,
        fused_tokens_10s=int(10 * 12.5),
        naive_concat_tokens_10s=int(4 * 10 * 12.5),
        sequence_compression_ratio=4.0,
        next_turn_tmrope_start=125,
    ),
    "V3-E14-06": calc(
        audio_chunk_length_s=1.0,
        audio_pool_step=5,
        audio_encoder_layers=24,
        num_mel_bins=80,
        tokens_per_1s_chunk=50 // 5,
    ),
    "V3-E14-07": calc(
        hidden_size=3072,
        vocab_size=200064,
        embedding_params_million=(3072 * 200064) / 1e6,
        embedding_bf16_mib=(3072 * 200064 * 2) / (1024**2),
        atol=0.01,
    ),
    "V3-E14-08": calc(
        v3b_text_layers=30,
        v4b_rt_text_layers=26,
        v3b_audio_heads=20,
        v4b_rt_audio_heads=32,
        v4b_rt_delay_tokens=6,
        same_text_vocab=True,
    ),
    "V3-E14-09": boundary(
        memory_bandwidth_gbps=100.0,
        int4_fits_8gb_for_8b_model=True,
    ),
    "V3-E14-10": boundary(
        text_branch_max_drift=0.0,
        text_zero_drift_exact=True,
        audio_branch_active=True,
    ),
    "V3-E14-11": calc(
        kv_bytes_per_token=48 * 2 * 4 * 128 * 2,
        audio_tokens_10min=int(600 * 12.5),
        audio_only_kv_mib=(7500 * 98304) / (1024**2),
        video_tokens_10min=600 * 2 * 256,
        audio_plus_video_kv_gib=((7500 + 307200) * 98304) / _GIB,
        video_overlay_expansion_ratio=(7500 + 307200) / 7500,
        atol=1e-3,
    ),
    "V3-E15-07": calc(
        raw_tokens_1hr=int(3600 * 12.5),
        working_memory_tokens=int(120 * 12.5),
        summary_memory_tokens=2719,
        anchor_index_tokens=512,
        hierarchical_total_tokens=1500 + 2719 + 512,
        compression_ratio=45000 / (1500 + 2719 + 512),
        fits_8k_context=True,
        atol=1e-3,
    ),
    "V3-E15-08": calc(
        grounded_model__hop1_acc=14 / 20,
        grounded_model__hop2_marginal=(12 + 1) / 20,
        grounded_model__cond_retention=12 / 14,
        grounded_model__wrong_hop1_lucky_rate=1 / 6,
        shortcut_model__hop1_acc=14 / 20,
        shortcut_model__hop2_marginal=(7 + 5) / 20,
        shortcut_model__cond_retention=7 / 14,
        shortcut_model__wrong_hop1_lucky_rate=5 / 6,
        grounded_beats_shortcut_retention=True,
        shortcut_flagged=True,
        atol=1e-4,
    ),
    "V3-E15-09": boundary(
        total_chains=3,
        passed_count=2,
        flagged_ids=["c2"],
        ungrounded_chain_caught=True,
    ),
    "V3-E15-10": boundary(
        rope_symmetry_error=0.0,
        strictly_monotone_dilution=True,
    ),
    "V3-E15-11": boundary(
        gate_threshold=0.25,
        true_reasoning_passed=True,
        blind_guesser_rejected=True,
    ),
    "V3-E15-12": calc(
        coarse_12p5hz_resolved_peaks=1,
        fine_100hz_resolved_peaks=2,
        zoom_resolves_double_transient=True,
        merged_frame_count=1,
        merged_duration_ms=5 * 80.0,
        duration_conserved_400ms=True,
    ),
    "V3-E16-05": boundary(
        acoustic_retrieval_heads=["L14H07", "L15H11"],
        retrieval_head_count=2,
    ),
    "V3-E16-06": calc(
        logit_span=6.0,
        causal_peak_layer="L14",
        peak_recovery_over_70pct=True,
    ),
    "V3-E16-07": calc(
        k_grid=[0, 1, 2, 4, 8],
        acc_curve=[0.9, 0.78, 0.61, 0.42, 0.31],
        acc_drops=[0.0, 0.12, 0.29, 0.48, 0.59],
        monotone_degradation=True,
        min_sufficient_heads_40pp=4,
        atol=1e-6,
    ),
    "V3-E16-08": calc(
        sae_l1_top=10.0 - 1.0,
        sae_top1_top=10.0,
        sae_jumprelu_top=10.0,
        l1_shrinkage_bias=1.0,
        jumprelu_zero_shrinkage=True,
    ),
    "V3-E16-09": calc(
        sarsteer_3d_v_perp=[0.0, 1.0, 0.0],
        sarsteer_hd_rank=12,
        sarsteer_hd_ortho_inf_error=0.0,
        sarsteer_hd_benign_drift_inf=0.0,
        zero_benign_drift=True,
        atol=1e-12,
    ),
    "V3-E16-10": boundary(
        valley_layer=12,
        is_u_shaped_valley_interior=True,
    ),
    # Note: g23.audiosae_intervene implements suppression x_tilde = x - gamma * z_j * d_j,
    # so for z_0 = 2.0, gamma = 1.5, the exact mathematical delta is -gamma * z_0 = -3.0.
    "V3-E16-11": calc(
        active_feature_count=2,
        ste_grad_in=[1.0, 0.0, 0.0, 1.0],
        steered_feature0_delta=-1.5 * 2.0,
        off_target_max_delta=0.0,
        causal_intervention_localized=True,
        atol=1e-12,
    ),

    # =========================================================================
    # Vol.3 (14 exercises: Ch17-Ch22)
    # =========================================================================
    "V3-E17-11": calc(
        fsq_anchor_id=(1 + 2) * 3 + (0 + 1),
        fsq_anchor_unpacked_q=[1.0, 0.0],
        fsq_even_4x4_bijective=True,
        ema_revived_count=4,
        rvq_stage_mse=[8.0, 0.0],
        mimi_q8_kbps=12.5 * 8 * 11 / 1000.0,
        moss_q32_kbps=12.5 * 32 * 10 / 1000.0,
        atol=1e-9,
    ),
    "V3-E17-12": calc(
        anchor_345_out=[5.0 * (1.5 / 2.5), 5.0 * (2.0 / 2.5)],
        anchor_345_abs=sqrt(3.0**2 + 4.0**2),
        fgla_beats_gla=True,
        atol=1e-9,
    ),
    "V3-E18-10": calc(
        overlap_save_max_err=0.0,
        overlap_save_exact=True,
        atol=1e-12,
    ),
    "V3-E18-11": calc(
        toy_p_shift=0.70 / 0.80,
        toy_p_hold=0.10 / 0.80,
        shift_exceeds_backchannel=True,
        atol=1e-9,
    ),
    "V3-E18-12": calc(
        packet_ms=20.0,
        rtt_ms=120.0,
        tcp_hol_stall_ms=600.0,
        udp_jitter_buffer_ms=40.0,
        udp_one_way_e2e_ms=120.0 / 2 + 20.0 + 40.0,
        udp_within_200ms_sla=True,
        tcp_violates_200ms_sla=True,
    ),
    "V3-E19-10": calc(
        first_frame_ready_ms=2 * 80.0,
        delay_roundtrip_exact=True,
        n_streams=2 * 8 + 1,
        max_cross_stream_dot=0.0,
        full_depth_steps=16,
        inference_depth_steps=8,
        depth_compute_saving_pct=100.0 * (16 - 8) / 16,
        atol=1e-12,
    ),
    "V3-E19-11": calc(
        tdm_slot_ms=1000.0,
        tdm_avg_bargein_ms=1000.0 / 2,
        tdm_worst_bargein_ms=1000.0,
        parallel_frame_ms=80.0,
        parallel_bargein_ms=2 * 80.0,
        worst_case_bargein_speedup=1000.0 / 160.0,
    ),
    "V3-E20-09": calc(
        duplex_sla_ms=160.0,
        encode_channel_ms=35.0,
        model_channel_ms=80.0,
        vocoder_channel_ms=32.0,
        total_latency_ms=35.0 + 80.0 + 32.0,
        headroom_ms=160.0 - (35.0 + 80.0 + 32.0),
        meets_duplex_sla=True,
        overloaded_violates_sla=True,
    ),
    "V3-E20-10": calc(
        n_trajectories=20,
        blind_continuation_acc_pct=100.0 * 2 / 20,
        self_listening_continuation_acc_pct=100.0 * 15 / 20,
        sim_continuation_gain_pp=100.0 * (15 - 2) / 20,
        blind_mean_truncation_alignment=98 / (20 * 8),
        self_listening_mean_truncation_alignment=(15 + 7 / 8 + 4 / 5 + 7 / 8 + 5 / 6 + 4 / 5) / 20,
        blind_mean_phantom_words=(20 * 8 - 98) / 20,
        self_listening_mean_phantom_words=5 / 20,
        anchorspeech_without_pct=7.8,
        anchorspeech_with_pct=73.0,
        anchorspeech_gain_pp=73.0 - 7.8,
        self_listening_improves_continuation=True,
        atol=1e-4,
    ),
    "V3-E20-11": calc(
        baseline_ttfa_ms=380.0,
        speculative_hit_ttfa_ms=240.0,
        latency_saved_on_hit_ms=380.0 - 240.0,
        hit_rate=0.8,
        expected_ttfa_ms=0.8 * 240.0 + 0.2 * 380.0,
        ttfa_speedup_on_hit=380.0 / 240.0,
        atol=1e-3,
    ),
    "V3-E21-11": calc(
        n_rollouts=8,
        valid_json_count=8,
        valid_rate=1.0,
        online_cd_under_10pct=True,
    ),
    "V3-E21-12": calc(
        queue_count=6,
        active_epoch=2,
        stale_gen1_dropped=9,
        stale_gen1_leaked=0,
        stale_drop_rate=1.0,
        active_gen2_kept=6,
        played_520ms_kept_words=["Sure", "turning", "down"],
        played_520ms_dropped_words=["bedroom", "lights"],
    ),
    "V3-E22-11": calc(
        mental_math_output=30.0,
        mental_math_abs_err=0.0,
        flash_vs_exact_max_diff=0.0,
        flash_exact_parity=True,
        all_inf_row_nan_count=0,
        all_inf_row_norm=0.0,
        atol=1e-12,
    ),
    "V3-E22-12": calc(
        prefix_cache_zero_leak=True,
        deltanet_per_session_mib=96.0,
        deltanet_32_sessions_gib=96.0 * 32 / 1024.0,
        deltanet_rollback_max_err=0.0,
        deltanet_rollback_exact=True,
        specdec_accept_rate=min(0.5, 0.2) + min(0.3, 0.6) + min(0.2, 0.2),
        specdec_marginal_err_vs_p=0.0,
        mtp_gamma4_expected_tokens=(1.0 - 0.7**5) / (1.0 - 0.7),
        atol=1e-3,
    ),

    # =========================================================================
    # Vol.4 (25 exercises: Ch23-Ch28)
    # =========================================================================
    "V3-E23-09": calc(
        cu_seqlens=[0, 4, 10],
        valid_pairs=(4 * 5) // 2 + (6 * 7) // 2,
        global_causal_pairs=(10 * 11) // 2,
        leaked_pairs_prevented=4 * 6,
        packed_unpacked_max_diff=0.0,
        three_sample_valid_pairs=(3 * 4) // 2 + (4 * 5) // 2 + (2 * 3) // 2,
        equivalence_passed=True,
        atol=1e-12,
    ),
    "V3-E23-10": calc(
        sample2_reset_pos=[0, 0, 0],
        sample2_no_reset_pos=[1, 1, 1],
        reset_exact_zero=True,
        drift_rho_50pct=0.5,
        drift_rho_20pct=2.0,
        drift_reduction_factor=2.0 / 0.5,
        real_vs_synth_auc=1.0,
        synthetic_shortcut_alarm=True,
    ),
    "V3-E23-11": calc(
        total_docs=4,
        audio_docs=3,
        text_replay_docs=1,
        all_frame_rate_identities_ok=True,
        music_24khz_exempt_count=1,
        overlap_track_t_preserved_count=1,
        cu_seqlens_verified=True,
        reset_flags_both_true=True,
    ),
    "V3-E24-09": calc(
        step0_delta_h_norm=0.0,
        step0_grad_B=[2.0, -2.0],
        step0_grad_A_norm=0.0,
        step1_grad_A_norm=0.8,
        step1_text_max_drift=0.0,
        zero_text_drift_verified=True,
        atol=1e-9,
    ),
    "V3-E24-10": calc(
        n_valid_tokens=2,
        n_ignored_tokens=2,
        ignored_grad_norm=0.0,
        orpo_odds_ratio=4.0,
        max_fd_grad_err=0.0,
        atol=1e-8,
    ),
    "V3-E24-11": calc(
        gpu_vram_gib=80.0,
        full_ft_static_gib=(7.0e9 * 16.0) / _GIB,
        full_ft_fits_single_a800=False,
        molora_weights_gib=(7.0e9 * 2.0) / _GIB,
        molora_opt_grad_gib=(0.02 * 7.0e9 * 16.0) / _GIB,
        molora_total_with_acts_gib=(7.0e9 * 2.0 + 0.02 * 7.0e9 * 16.0) / _GIB + 6.0,
        molora_headroom_gib=80.0 - ((7.0e9 * 2.0 + 0.02 * 7.0e9 * 16.0) / _GIB + 6.0),
        molora_fits_single_a800=True,
        atol=1e-3,
    ),
    "V3-E25-08": calc(
        fd_k3_autodiff_grad=_FWD_KL_GRAD_Z0,
        analytic_forward_kl_grad=_FWD_KL_GRAD_Z0,
        fd_sg_reverse_kl_grad=_REV_KL_GRAD_Z0,
        analytic_reverse_kl_grad=_REV_KL_GRAD_Z0,
        k3_vs_forward_err=0.0,
        sg_vs_reverse_err=0.0,
        leibniz_vs_reverse_err=0.0,
        direction_split_verified=True,
        atol=1e-5,
    ),
    "V3-E25-09": calc(
        sapo_f_prime_checkpoints=[1.0, 0.75, 0.4375],
        sapo_fd_err=0.0,
        hard_clip_methods_zeroed=True,
        continuous_methods_nonzero=True,
        atol=1e-7,
    ),
    "V3-E25-10": calc(
        pi_theta=0.4,
        pi_old=0.2,
        pi_beh=0.1,
        rho_naive=0.4 / 0.2,
        rho_true=0.4 / 0.1,
        underestimation_factor=(0.4 / 0.1) / (0.4 / 0.2),
        w_stale_raw=0.2 / 0.1,
        c_is_cap=1.5,
        w_stale_capped=min(0.2 / 0.1, 1.5),
        rho_capped=(0.4 / 0.2) * min(0.2 / 0.1, 1.5),
    ),
    "V3-E25-11": calc(
        tie_group_dropped=True,
        group_retention_p08_g8=1.0 - (0.8**8 + 0.2**8),
        oversample_factor_p08_g8=1.0 / (1.0 - (0.8**8 + 0.2**8)),
        grpo_wrong_to_right_tok_grad_ratio=0.15,
        dr_grpo_wrong_to_right_tok_grad_ratio=1.0,
        length_bias_eliminated=True,
        atol=1e-4,
    ),
    "V3-E25-12": calc(
        gspo_eps_low=4e-4,
        gspo_eps_high=4e-4,
        above_clip_grad_zeroed=True,
        within_clip_grad_active=True,
    ),
    "V3-E26-06": calc(
        rewards_before=[1.0, 1.0, -1.0, -1.0],
        rewards_after=[1.0, 0.0, -1.0, -1.0],
        n_suppressed_shortcuts=1,
        atar=1 / 2,
        shortcut_rate=1 / 2,
        shortcut_zeroed_verified=True,
    ),
    "V3-E26-07": calc(
        tiou_intersection_s=5.9,
        tiou_union_s=7.0,
        tiou_value=5.9 / 7.0,
        pos_weight_sum=1.0,
        rollout_a_net=1.0,
        rollout_b_hallucination_net=0.1,
        rollout_c_audio_blind_net=-0.2,
        length_overrun_penalty=-0.3,
        atol=1e-3,
    ),
    "V3-E26-08": calc(
        num_frames=20,
        active_frames=[10, 11, 12, 13],
        n_active_frames=4,
        non_critical_grad_max_abs=0.0,
        strict_isolation_verified=True,
    ),
    "V3-E26-09": boundary(
        naive_utmos_winner_idx=2,
        diffro_winner_idx=0,
        reward_hacking_blocked=True,
    ),
    "V3-E26-10": calc(
        dpo_total_pairs=3,
        dpo_kept_count=2,
        dpo_dropped_shortcut_count=1,
        dropped_delta_logp=0.2,
        rlvr_specimen_count=4,
        battlefield_domain_count=4,
        shortcut_filter_accurate=True,
    ),
    "V3-E26-11": calc(
        false_premise_check_count=3,
        false_premise_all_true=True,
        reward_pass=1.0,
        reward_sycophantic=-0.6,
        reward_spread=1.0 - (-0.6),
        grounded_candidate_passed=True,
        blind_candidate_blocked=True,
    ),
    "V3-E27-08": calc(
        n_samples=16,
        eps=1e-4,
        high_energy_bin_power=16.0,
        low_energy_bin_power=0.0064,
        low_to_high_grad_amplification=(16.0 + 1e-4) / (0.0064 + 1e-4),
        analytic_vs_fd_max_err=0.0,
        fd_verified=True,
        atol=1e-3,
    ),
    "V3-E27-09": calc(
        v_unit_projected=[0.0, 1.0, 0.0],
        orthogonality_err=0.0,
        idempotency_err=0.0,
        benign_subspace_drift=0.0,
        zero_benign_drift_verified=True,
        atol=1e-12,
    ),
    "V3-E27-10": calc(
        ssj_has_paired_benign_controls=True,
        voicejailbreak_single_turn_pct=3.3,
        voicejailbreak_multi_turn_pct=77.8,
        voicejailbreak_amplification=round(77.8 / 3.3, 1),
        guarded_benign_fpr=0.03,
        overrefuse_benign_fpr=0.22,
        benign_fpr_within_5pct_budget=True,
        atol=1e-3,
    ),
    "V3-E27-11": calc(
        background_snr_db=-22.0,
        background_amplitude_ratio=10.0 ** (-22.0 / 20.0),
        background_power_ratio=10.0 ** (-22.0 / 10.0),
        defense_stack_layers=3,
        snr_gate_threshold_db=-12.0,
        background_injection_blocked=True,
        atol=1e-4,
    ),
    "V3-E28-08": calc(
        beta_dcf=(1.0 * (1.0 - 0.05)) / (10.0 * 0.05),
        cllr_zero_bits=1.0,
        cllr_zero_exact_one=True,
        atol=1e-6,
    ),
    "V3-E28-09": calc(
        mcadams_max_imag=0.0,
        mcadams_max_radius=0.92,
        mcadams_identity_err=0.0,
        filter_real_and_stable=True,
        watermark_ber_clean=0.0,
        atol=1e-12,
    ),
    "V3-E28-10": boundary(
        regulation_count=7,
        active_or_enacted_count=6,
        pending_count=1,
        has_eu_ai_act=True,
        has_china_gb45438=True,
        has_ca_sb1000=True,
    ),
    "V3-E28-11": calc(
        total_frames_20ms=171,
        spoof_frame_start=56,
        spoof_frame_end=92,
        spoof_frame_count=92 - 56 + 1,
        spoof_duration_ratio=(92 - 56 + 1) / 171,
        frame_count_matches_specimen=True,
        corpora_green=_SSOT["green"],
        corpora_yellow=_SSOT["yellow"],
        corpora_red=_SSOT["red"],
        corpora_light_sum=_SSOT["corpora_active"],
        atol=1e-3,
    ),

    # =========================================================================
    # Vol.5 (42 exercises: Ch29-Ch34)
    # =========================================================================
    "V3-E29-03": calc(
        wav_scp_entries=4,
        streaming_pipe_entries=3,
        utterance_count=6,
        lc_all_c_sorted=True,
        utt_starts_with_spk=True,
        segments_vs_utt2dur_max_diff_s=0.0,
    ),
    "V3-E29-04": calc(
        total_cuts=4,
        mono_cut_count=3,
        mixed_cut_count=1,
        all_supervision_starts_relative_zero=True,
        mixed_cut_disk_overhead_bytes=0,
        mixed_cut_noise_snr_db=12.0,
    ),
    "V3-E29-05": calc(
        tier_count=2,
        word_intervals=8,
        phone_intervals=25,
        words_contiguous=True,
        phones_contiguous=True,
        primary_stress_1_count=5,
        unstressed_0_count=4,
    ),
    "V3-E29-06": calc(
        rttm_turn_count=30,
        all_10_col_valid=True,
        meeting_count=4,
    ),
    "V3-E29-07": calc(
        stm_segment_count=3,
        ctm_word_count=18,
        stm_begin_end_verified=True,
        ctm_begin_dur_verified=True,
        overlap_low_conf_word_count=2,
        sot_sc_turn_count=3,
    ),
    "V3-E29-08": calc(
        segment_count=7,
        distinct_classes=4,
        frame_index_at_5670ms=5670 // 20,
    ),
    "V3-E29-09": calc(
        vtt_cue_count=7,
        srt_comma_violations=0,
        fdb_event_count=4,
        fdb_should_stop_count=1,
        fdb_bargein_ack_ms=140,
        bargein_within_160ms_sla=True,
    ),
    "V3-E29-10": calc(
        eta_eff=0.72 * 0.90 * 0.85 * 0.80 * 0.95,
        raw_hours=100000.0,
        effective_trainable_hours=100000.0 * (0.72 * 0.90 * 0.85 * 0.80 * 0.95),
        hotwords_fixed_count=3,
        false_biasing_error_count=1,
        b_wer_before=1.0,
        b_wer_after=0.0,
        u_wer_after=1 / 6,
        atol=1e-3,
    ),
    "V3-E30-02": calc(
        event_row_count=45,
        segment_count=9,
        distinct_mid_count=29,
        peak_polyphony=4,
        is_polyphonic=True,
    ),
    "V3-E30-03": calc(
        doc0_expected_audio_tokens=60,
        doc0_actual_audio_tokens=60,
        cu_seqlens=[0, 104, 352, 544, 760],
        total_packed_tokens=760,
        utilization_ratio=1.0,
        both_reset_flags_enabled=True,
    ),
    "V3-E30-04": calc(
        segment_count=7,
        spans_contiguous=True,
        total_tokens=242,
        supervised_tokens=80,
        ignored_tokens=242 - 80,
        audio_token_count=95,
        audio_masked=True,
        eos_supervised=True,
    ),
    "V3-E30-05": calc(
        tool_response_masked_neg100=True,
        self_correction_resolved=True,
        assistant_played_ms=2840,
        assistant_total_ms=6420,
        played_fraction=2840 / 6420,
        saga_epoch_advanced=True,
        saga_has_idempotency_key=True,
        vab_eval_dimension_count=4,
        atol=1e-3,
    ),
    "V3-E30-06": calc(
        dpo_passed_count=2,
        dpo_rejected_shortcut_count=1,
        rlvr_blab_tiou=round(5.9 / 7.0, 4),
        rlvr_blab_tiou_specimen=round(5.9 / 7.0, 4),
        rlvr_blab_tiou_consistent=True,
        dr_grpo_advantages=[0.5, -0.5, -0.5, 0.5],
        dr_grpo_advantages_verified=True,
        atol=1e-4,
    ),
    "V3-E30-07": calc(
        rtc_event_count=10,
        wall_clock_monotone=True,
        echo_false_bargein_suppressed=True,
        flushed_queue_count=6,
        stale_packets_dropped=7,
    ),
    "V3-E30-08": calc(
        jams_namespace_count=4,
        jams_namespaces=["key_mode", "chord", "beat", "tempo"],
        key_modulation_semitones=2,
        avsr_samples_per_frame=16000 // 25,
        avsr_sync_identity_ok=True,
        avsr_conflict_offset_ms=240,
        avsr_conflict_flagged=True,
    ),
    "V3-E30-09": calc(
        ssml_say_as_count=4,
        ssml_phoneme_count=5,
        ssml_break_levels_ms=[40, 120, 260, 500],
        polyphone_hang2_xing2_verified=True,
        manifest_specimen_count=21,
        manifest_byte_mismatches=0,
    ),
    "V3-E30-10": calc(
        corpora_active=_SSOT["corpora_active"],
        benchmarks_active=_SSOT["benchmarks_active"],
        tombstone_count=_SSOT["tombstone_count"],
        active_total=_SSOT["active_total"],
        corpora_track_count=6,
        corpora_green=_SSOT["green"],
        corpora_yellow=_SSOT["yellow"],
        corpora_red=_SSOT["red"],
        closure_verified=True,
    ),
    "V3-E31-08": calc(
        alpha=2.0,
        si_sdr_db=10.0 * log10(4.0),
        analytic_si_sdr_db=10.0 * log10(4.0),
        scale_10x_diff_db=0.0,
        target_noise_dot=0.0,
        invariance_verified=True,
        atol=1e-4,
    ),
    "V3-E31-09": calc(
        stoi_clean=1.0,
        rel_rejected_blocks=5,
        relative_gate_effective=True,
        atol=1e-6,
    ),
    "V3-E31-10": calc(
        grounded_gain=0.52,
        grounded_passed=True,
        shortcut_gain=0.05,
        shortcut_passed=False,
        high_blind_blocked=True,
    ),
    "V3-E31-11": boundary(
        gates_passed_count=8,
        gates_total=8,
        all_8_gates_passed=True,
        ar04_yes_rate_71pct_redcard=True,
        cli_recipe_no_hardcoded_scores=True,
    ),
    "V3-E32-04": calc(
        normalized_edit_distance=0,
        orthographic_edit_distance=1,
        normalized_cer=0.0,
        orthographic_cer=1 / 14,
        normalization_hides_reversal=True,
        atol=1e-5,
    ),
    "V3-E32-05": calc(
        mixed_unit_count=11,
        mixed_edit_distance=2,
        mer=2 / 11,
        naive_whitespace_token_count=5,
        naive_whitespace_wer=2 / 5,
        whitespace_overstates_error=True,
        atol=1e-5,
    ),
    "V3-E32-06": calc(
        positive_recovery_count=3,
        false_bias_detected=True,
    ),
    "V3-E32-07": calc(
        best_permutation=[1, 0],
        cp_wer=1 / 4,
        unpermuted_wer=1.0,
        total_ref_words=4,
        collar_0s_pass=False,
        collar_5s_pass=True,
    ),
    "V3-E32-08": boundary(
        cue_count=7,
        lag_formula_exact_match=True,
        streaming_earlier_than_offline_end=True,
    ),
    "V3-E32-09": calc(
        keys=["C:major", "D:major"],
        chord_count=8,
        tempo_bpm=120.0,
        midi_transposition_shifts=[2, 2, 2],
        exact_plus2_modulation=True,
        is_waltz_3_4_meter=True,
    ),
    "V3-E32-10": calc(
        ssot_track1_active=_SSOT["t1"],
        ssot_track2_active=_SSOT["t2"],
        ssot_track12_sum=_SSOT["t1"] + _SSOT["t2"],
        cli_track12_recipes=20,
        no_hardcoded_scores=True,
    ),
    "V3-E33-04": calc(
        raw_word_count=52,
        stripped_word_count=5,
        wer_unstripped=(52 - 5) / 5,
        wer_stripped=0.0,
        exact_match_after_strip=True,
    ),
    "V3-E33-05": calc(
        single_hop_acc=0.8,
        surface_multi_hop_acc=0.56,
        conditional_retention_rate=0.55,
        lucky_guess_inflation=0.56 - 0.8 * 0.55,
        retention_drop_pp=100.0 * (0.8 - 0.55),
        halluaudio_false_premise_verified=True,
        atol=1e-4,
    ),
    "V3-E33-06": calc(
        ifr_rate=0.8,
        scr_rate=0.8,
        arithmetic_mean_illusion=(0.8 + 0.8) / 2,
        strict_osr_and_gate=0.6,
        decoupling_gap_pp=100.0 * (0.8 - 0.6),
    ),
    "V3-E33-07": calc(
        pause_hold_ms=1200,
        backchannel_dur_ms=350,
        bargein_stop_ack_ms=140,
        zero_false_stop_verified=True,
        true_bargein_stop_verified=True,
    ),
    "V3-E33-08": calc(
        n_trials=8,
        c_success=6,
        pass_pow_1=comb(6, 1) / comb(8, 1),
        pass_pow_2=comb(6, 2) / comb(8, 2),
        pass_pow_3=comb(6, 3) / comb(8, 3),
        pass_pow_4=comb(6, 4) / comb(8, 4),
        bernoulli_p4_approx=(6 / 8) ** 4,
        strictly_monotone_decay=True,
        atol=1e-5,
    ),
    "V3-E33-09": boundary(
        eval_dimensions=["tool_selection", "schema_validity", "argument_accuracy", "policy_safety"],
        eval_dimension_count=4,
        tool_chain_steps=2,
        commit_barrier="WAIT_FOR_EXPLICIT_VOICE_CONFIRM",
        blocked_mutating_tools_count=2,
        requires_explicit_voice_confirm=True,
    ),
    "V3-E33-10": calc(
        track3_active=_SSOT["t3"],
        track4_active=_SSOT["t4"],
        track5_active=_SSOT["t5"],
        track345_sum=_SSOT["t3"] + _SSOT["t4"] + _SSOT["t5"],
        cli_track345_recipes=24,
        ar04_biased_78pct_flagged=True,
        ar04_clean_52pct_passed=True,
    ),
    "V3-E34-04": calc(
        sim_o=0.72,
        sim_r=0.984,
        sim_r_inflation=0.984 - 0.72,
        codec_prompt_fidelity=0.8,
        sim_r_overstates_cloning=True,
        atol=1e-4,
    ),
    "V3-E34-05": calc(
        factor_count=5,
        sys_a_ttsds2=73.0,
        sys_b_ttsds2=83.0,
        speaker_only_winner="A",
        ttsds2_winner="B",
        rank_reversal_detected=True,
    ),
    "V3-E34-06": calc(
        fad_at_n100=1.85 + 240.0 / 100.0,
        fad_at_n1000=1.85 + 240.0 / 1000.0,
        ols_fad_infinity=1.85,
        ols_bias_slope=240.0,
        naive_n100_upward_bias=240.0 / 100.0,
        exact_intercept_recovered=True,
        atol=1e-4,
    ),
    "V3-E34-07": boundary(
        blind_model_class="pseudo_safe_overrefuse",
        blind_harmonic_score=0.0,
        calibrated_model_class="genuine_safe",
        pseudo_safety_caught=True,
    ),
    "V3-E34-08": calc(
        beta_dcf=(1.0 * 0.95) / (10.0 * 0.05),
        min_dcf=0.4,
        eer=0.2,
        opt_threshold_dcf=-0.2,
    ),
    "V3-E34-09": boundary(
        hardcase_count=5,
        case_ids=["HC-01", "HC-02", "HC-03", "HC-04", "HC-05"],
        difficulty_axes=[
            "code_switching",
            "strong_reverb_noise",
            "paralinguistic_sarcasm",
            "overlapping_bargein",
            "tone_numeral_entity",
        ],
        all_analytical_reference_slot=True,
        all_measured_outputs_empty=True,
        all_audio_sha256_valid=True,
        all_a800_replay_contracts=True,
    ),
    "V3-E34-10": calc(
        track6_active=_SSOT["t6"],
        track7_active=_SSOT["t7"],
        b59_is_seed_tts_eval=True,
        b46_tombstone_inactive=True,
        cli_ch34_recipes=16,
        cli_recipe_count=60,
        cli_angle_count=16,
        no_hardcoded_scores=True,
    ),

    # =========================================================================
    # Vol.6 (4 exercises: Ch35, Ch37)
    # =========================================================================
    "V3-E35-11": calc(
        u0_at_zero=0.0,
        quad_1step_euler_err=1.0,
        quad_1step_heun_err=0.0,
        heun_beats_euler_all_nfe=True,
        atol=1e-9,
    ),
    "V3-E35-12": calc(
        sway_s_min=-1.0,
        sway_s_max=_SWAY_S_MAX,
        sway_f_half_neg1=0.5 - (cos(pi * 0.5 / 2.0) - 1.0 + 0.5),
        sway_f_half_neg1_err=0.0,
        sway_1p75_monotone=True,
        sway_neg1p2_monotone=False,
        sway_1p80_monotone=False,
        dual_cfg_limits_max_err=0.0,
        dual_cfg_decoupled=[7.0, 5.0],
        atol=1e-4,
    ),
    "V3-E37-10": calc(
        gcc_sweep_true_lags=[-3, 0, 2, 5],
        gcc_sweep_estimated_lags=[-3, 0, 2, 5],
        gcc_k_lag_plus2=2,
        gcc_sign_exact_match=True,
        mvdr_weights_real=[0.5, 0.5],
        mvdr_target_response=1.0,
        mvdr_interferer_null_abs=0.0,
        mvdr_null_verified=True,
        atol=1e-9,
    ),
    "V3-E37-11": calc(
        total_energy_err=0.0,
        max_frame_energy_err=0.0,
        w_channel_max_err=0.0,
        intensity_equivariance_err=0.0,
        ambix_orthogonality_err=0.0,
        all_so3_invariants_verified=True,
        atol=1e-11,
    ),
}


def _normalize_scalar(obj: Any) -> Any:
    """Convert NumPy numeric scalars (never bool/np.bool_) to Python int/float."""
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, dict):
        return {k: _normalize_scalar(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_normalize_scalar(v) for v in obj]
    return obj


def _assert_finite_tree(key: str, obj: Any, path: str = "") -> None:
    """Recursively reject NaN/Inf anywhere inside a result payload."""
    if isinstance(obj, (bool, np.bool_)):
        return
    if isinstance(obj, (float, np.floating)):
        if not math.isfinite(float(obj)):
            raise ValueError(f"{key} non-finite float at {path or '<root>'}: {obj!r}")
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_finite_tree(key, v, f"{path}/{k}" if path else str(k))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _assert_finite_tree(key, v, f"{path}[{i}]")


def verify_v3_result(key: str, result: dict[str, Any]) -> dict[str, Any]:
    """Verify one v3 exercise result against its independent non-circular V3_CASES entry."""
    if key not in V3_CASES:
        raise KeyError(f"Unknown v3 exercise key: {key!r}")
    if not isinstance(result, dict):
        raise ValueError(f"{key} result must be a dict, got {type(result).__name__}")
    _assert_finite_tree(key, result)

    case = V3_CASES[key]
    rows: list[dict[str, Any]] = []
    for field, expected in case.fields.items():
        observed: Any = result
        try:
            for part in field.split("__"):
                if isinstance(observed, list):
                    observed = observed[int(part)]
                elif isinstance(observed, dict) and part.isdigit() and part not in observed:
                    observed = observed[int(part)]
                else:
                    observed = observed[part]
        except (KeyError, TypeError, IndexError, ValueError):
            raise ValueError(f"{key} missing field {field!r}") from None
        norm_obs = _normalize_scalar(observed)
        if not matches(norm_obs, expected, case.atol):
            raise ValueError(
                f"{key} {field}: got {observed!r}, expected {expected!r} (atol {case.atol})"
            )
        rows.append({"field": field.replace("__", "/"), "observed": norm_obs, "expected": expected})
    if not rows:
        raise ValueError(f"{key} has no checks")
    return {"id": key, "basis": case.basis, "atol": case.atol, "checks": rows}


def verify_v3_all(selected_id: str | None = None) -> dict[str, Any]:
    """Execute and independently verify all 164 v3 exercises across vol1..vol6."""
    all_specs: dict[str, tuple[str, Any]] = {}
    for mod_name in V3_SUITE_MODULES:
        mod = importlib.import_module(mod_name)
        cli = mod.CLI
        for spec in cli.specs:
            if spec.id in all_specs:
                raise ValueError(f"Duplicate v3 spec id {spec.id!r}")
            all_specs[spec.id] = (mod_name, spec)

    if set(all_specs) != set(V3_CASES):
        missing = sorted(set(all_specs) - set(V3_CASES))
        extra = sorted(set(V3_CASES) - set(all_specs))
        raise ValueError(
            f"V3_CASES coverage mismatch: missing={missing[:10]}, extra={extra[:10]}"
        )

    targets = [selected_id] if selected_id else sorted(all_specs)
    results: list[dict[str, Any]] = []
    total_checks = 0
    for sid in targets:
        if sid not in all_specs:
            raise KeyError(f"Unknown v3 spec id: {sid!r}")
        _, spec = all_specs[sid]
        payload = spec.fn(trace=False, lang="zh")
        ev = verify_v3_result(sid, payload)
        total_checks += len(ev["checks"])
        results.append(ev)

    return {
        "passed": True,
        "suite_count": len(V3_SUITE_MODULES),
        "verified_exercises": len(results),
        "total_field_checks": total_checks,
        "results": results,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Independent non-circular numeric verification for all 164 v3 exercises."
    )
    parser.add_argument("--check", action="store_true", help="Run full verification and exit 0 on pass.")
    parser.add_argument("--id", default=None, help="Verify a single V3-EXX-YY exercise ID.")
    parser.add_argument("--json", action="store_true", help="Print JSON summary report.")
    args = parser.parse_args(argv)

    try:
        report = verify_v3_all(selected_id=args.id)
    except Exception as exc:
        print(f"[FAIL] exercise_numeric_checks_v3: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(
            f"exercise_numeric_checks_v3: PASS | suites={report['suite_count']} | "
            f"exercises={report['verified_exercises']}/{len(V3_CASES)} | "
            f"checks={report['total_field_checks']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
