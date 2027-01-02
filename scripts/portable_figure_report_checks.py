#!/usr/bin/env python3
"""Independent, hardcoded-baseline verifier for all 169 figures and 99 JSON reports.

Design philosophy (modeled on the sister microphone-array-signal-processing tutorial):
- Zero self-referential inventory discovery: expected counts (169 ZH PNGs = 99
  quantitative fig00-fig87 (excl. retired fig05/fig57b) + fig80b/fig82b + fig155-fig164
  + 70 palette-quantized concept fig88-fig154 + fig165-fig167; 169 EN PNGs; 99 strict
  per-figure JSON numerical reports), exact filenames, exact source scripts, exact
  dependency input sets, exact deterministic seeds, and all 729 per-report numeric
  field/type schema paths are hardcoded publication baselines rather than inferred
  from directory globs.
- End-to-end cryptographic provenance verification: verifies PNG headers, Pillow
  integrity, dimensions, palette quantization, exact tEXt provenance keys, and
  live SHA-256 digests of every source script, dependency input, numerical report,
  translation script, and translation table (catching stale PNGs immediately).
- Independent physics and regression oracles: enforces strict duplicate-key/finite
  JSON parsing across all 99 reports plus 54 independent domain-invariant math
  and regression assertions spanning every chapter and appendix.

Usage (from repository root):
    .venv/bin/python scripts/portable_figure_report_checks.py
    .venv/bin/python scripts/portable_figure_report_checks.py --json
    .venv/bin/python scripts/portable_figure_report_checks.py --report
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass, replace
import hashlib
import json
import math
from decimal import Decimal
from pathlib import Path
import re
import stat
import sys
from typing import Any, Callable

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from codes.chapters.ch00.io_contracts import strict_json_loads, validate_parent_chain
from scripts.manifest_utils import edition_cutoff_date

FigureNumber = int | str

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
MIN_PNG_WIDTH = 800
MIN_PNG_HEIGHT = 350
MAX_CONCEPT_PALETTE_COLORS = 256

SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
DIGEST16_HEX_RE = re.compile(r"^[0-9a-f]{16}$")
CJK_FULLWIDTH_RE = re.compile(
    r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\u3000-\u303f\uff00-\uffef]"
)

REPORT_TOP_LEVEL_KEYS = frozenset({
    "schema_version",
    "figure",
    "chapter",
    "seed",
    "source_script",
    "source_script_sha256",
    "generator_inputs",
    "metrics",
})

ZH_QUANT_TEXT_KEYS = frozenset({
    "FigureFilename",
    "SourceScript",
    "SourceScriptDigest",
    "SourceScriptSHA256",
    "GeneratorInputs",
    "NumericalReport",
    "NumericalReportDigest",
})

ZH_CONCEPT_TEXT_KEYS = frozenset({
    "FigureFilename",
    "SourceScript",
    "SourceScriptDigest",
    "SourceScriptSHA256",
    "GeneratorInputs",
})

EN_EXTRA_TEXT_KEYS = frozenset({
    "TranslationScript",
    "TranslationScriptDigest",
    "TranslationScriptSHA256",
    "TranslationTableDigest",
    "TranslationTableSHA256",
})

PNG_STANDARD_INFO_KEYS = frozenset({
    "dpi",
    "gamma",
    "transparency",
    "icc_profile",
    "chromaticity",
    "aspect",
    "srgb",
    "interlace",
})

EN_TRANSLATION_SCRIPT = "scripts/make_figures_en.py"
EN_TRANSLATION_TABLE = "scripts/figure_en_translations.json"
BOOK_MANIFEST_REL = "scripts/book_manifest.json"
SNAPSHOT_2026_12_REL = "reports/snapshots/2026-12.json"
LOCKFILE_REL = "codes/chapters/ch00/SOURCES.lock.json"

PART1_INPUTS: tuple[str, ...] = (
    "codes/chapters/ch00/core/math_foundations.py",
    "codes/chapters/ch00/io_contracts.py",
    "codes/chapters/ch00/quickstart_demo.py",
    "scripts/make_quant_part1.py",
    "scripts/quant_style.py",
)

PART2_INPUTS: tuple[str, ...] = (
    "codes/chapters/ch00/io_contracts.py",
    "scripts/make_quant_part2.py",
    "scripts/quant_style.py",
)

PART2_SNAPSHOT_INPUTS: tuple[str, ...] = (
    "codes/chapters/ch00/io_contracts.py",
    "reports/snapshots/2026-12.json",
    "scripts/make_quant_part2.py",
    "scripts/quant_style.py",
)

PART2_LOCKFILE_INPUTS: tuple[str, ...] = (
    "codes/chapters/ch00/SOURCES.lock.json",
    "codes/chapters/ch00/io_contracts.py",
    "scripts/make_quant_part2.py",
    "scripts/quant_style.py",
)


@dataclass(frozen=True)
class FigureContract:
    """Hardcoded publication contract for one published figure asset."""

    number: FigureNumber
    filename: str
    kind: str  # "quant" (99 quant figures) or "concept" (70 concept figures)
    source_script: str
    chapter: str | None
    report_path: str | None
    expected_seed: int | None
    expected_inputs: tuple[str, ...]


ASR_TABLE_INPUTS = (
    "reports/benchmark_sources.json",
    "reports/snapshots/2026-12.json",
    "scripts/asr_plot_data.py",
    "scripts/benchmark_evidence.py",
    "scripts/book_manifest.json",
)

FIGURE_CONTRACTS: tuple[FigureContract, ...] = (
    FigureContract(0, 'fig00_omni_overview.png', 'quant', 'scripts/make_quant_part1.py', 'ch00', 'codes/chapters/ch00/reports/figure00_omni_overview.json', 2026, PART1_INPUTS),
    FigureContract(1, 'fig01_ch00_sampling_aliasing.png', 'quant', 'scripts/make_quant_part1.py', 'ch00', 'codes/chapters/ch00/reports/figure01_ch00_sampling_aliasing.json', None, PART1_INPUTS),
    FigureContract(2, 'fig02_ch00_stft_cola_mel.png', 'quant', 'scripts/make_quant_part1.py', 'ch00', 'codes/chapters/ch00/reports/figure02_ch00_stft_cola_mel.json', 2026, PART1_INPUTS),
    FigureContract(3, 'fig03_ch00_conv_rf_scaling.png', 'quant', 'scripts/make_quant_part1.py', 'ch00', 'codes/chapters/ch00/reports/figure03_ch00_conv_rf_scaling.json', None, PART1_INPUTS),
    FigureContract(4, 'fig04_ch00_rope_kv_growth.png', 'quant', 'scripts/make_quant_part1.py', 'ch00', 'codes/chapters/ch00/reports/figure04_ch00_rope_kv_growth.json', None, PART1_INPUTS),
    FigureContract(6, 'fig06_ch01_rate_mismatch_ladder.png', 'quant', 'scripts/make_quant_part1.py', 'ch01', 'codes/chapters/ch01/reports/figure06_ch01_rate_mismatch_ladder.json', None, PART1_INPUTS),
    FigureContract(7, 'fig07_ch01_context_token_explosion.png', 'quant', 'scripts/make_quant_part1.py', 'ch01', 'codes/chapters/ch01/reports/figure07_ch01_context_token_explosion.json', None, PART1_INPUTS),
    FigureContract(8, 'fig08_ch01_voice_tax_gap.png', 'quant', 'scripts/make_quant_part1.py', 'ch01', 'codes/chapters/ch01/reports/figure08_ch01_voice_tax_gap.json', None, PART1_INPUTS),
    FigureContract(9, 'fig09_ch02_htk_vs_slaney_mel.png', 'quant', 'scripts/make_quant_part1.py', 'ch02', 'codes/chapters/ch02/reports/figure09_ch02_htk_vs_slaney_mel.json', None, PART1_INPUTS),
    FigureContract(10, 'fig10_ch02_ssl_stride_rf_compare.png', 'quant', 'scripts/make_quant_part1.py', 'ch02', 'codes/chapters/ch02/reports/figure10_ch02_ssl_stride_rf_compare.json', None, PART1_INPUTS),
    FigureContract(11, 'fig11_ch02_kmeans_purity_layers.png', 'quant', 'scripts/make_quant_part1.py', 'ch02', 'codes/chapters/ch02/reports/figure11_ch02_kmeans_purity_layers.json', 2026, PART1_INPUTS),
    FigureContract(12, 'fig12_ch02_projector_compression.png', 'quant', 'scripts/make_quant_part1.py', 'ch02', 'codes/chapters/ch02/reports/figure12_ch02_projector_compression.json', None, PART1_INPUTS),
    FigureContract(13, 'fig13_ch02_audio_encoder_rates.png', 'quant', 'scripts/make_quant_part1.py', 'ch02', 'codes/chapters/ch02/reports/figure13_ch02_audio_encoder_rates.json', None, PART1_INPUTS),
    FigureContract(14, 'fig14_ch03_rvq_residual_decay.png', 'quant', 'scripts/make_quant_part1.py', 'ch03', 'codes/chapters/ch03/reports/figure14_ch03_rvq_residual_decay.json', 2026, PART1_INPUTS),
    FigureContract(15, 'fig15_ch03_codebook_collapse_vs_fsq.png', 'quant', 'scripts/make_quant_part1.py', 'ch03', 'codes/chapters/ch03/reports/figure15_ch03_codebook_collapse_vs_fsq.json', 2026, PART1_INPUTS),
    FigureContract(16, 'fig16_ch03_mimi_three_bitrates.png', 'quant', 'scripts/make_quant_part1.py', 'ch03', 'codes/chapters/ch03/reports/figure16_ch03_mimi_three_bitrates.json', None, PART1_INPUTS),
    FigureContract(17, 'fig17_ch03_codec_bitrate_pesq_pareto.png', 'quant', 'scripts/make_quant_part1.py', 'ch03', 'codes/chapters/ch03/reports/figure17_ch03_codec_bitrate_pesq_pareto.json', None, PART1_INPUTS),
    FigureContract(18, 'fig18_ch03_vocoder_streaming_ola.png', 'quant', 'scripts/make_quant_part1.py', 'ch03', 'codes/chapters/ch03/reports/figure18_ch03_vocoder_streaming_ola.json', None, PART1_INPUTS),
    FigureContract(19, 'fig19_ch03_causal_vs_dit_latency.png', 'quant', 'scripts/make_quant_part1.py', 'ch03', 'codes/chapters/ch03/reports/figure19_ch03_causal_vs_dit_latency.json', None, PART1_INPUTS),
    FigureContract(20, 'fig20_ch04_delay_pattern_steps.png', 'quant', 'scripts/make_quant_part1.py', 'ch04', 'codes/chapters/ch04/reports/figure20_ch04_delay_pattern_steps.json', None, PART1_INPUTS),
    FigureContract(21, 'fig21_ch04_tmrope_40ms_timeline.png', 'quant', 'scripts/make_quant_part1.py', 'ch04', 'codes/chapters/ch04/reports/figure21_ch04_tmrope_40ms_timeline.json', None, PART1_INPUTS),
    FigureContract(22, 'fig22_ch04_dual_kv_memory.png', 'quant', 'scripts/make_quant_part1.py', 'ch04', 'codes/chapters/ch04/reports/figure22_ch04_dual_kv_memory.json', None, PART1_INPUTS),
    FigureContract(23, 'fig23_ch04_moe_active_params.png', 'quant', 'scripts/make_quant_part1.py', 'ch04', 'codes/chapters/ch04/reports/figure23_ch04_moe_active_params.json', None, PART1_INPUTS),
    FigureContract(24, 'fig24_ch04_omni_model_landscape.png', 'quant', 'scripts/make_quant_part1.py', 'ch04', 'codes/chapters/ch04/reports/figure24_ch04_omni_model_landscape.json', None, PART1_INPUTS),
    FigureContract(25, 'fig25_ch05_ctc_vs_aed_wer.png', 'quant', 'scripts/make_quant_part1.py', 'ch05', 'codes/chapters/ch05/reports/figure25_ch05_ctc_vs_aed_wer.json', None, PART1_INPUTS),
    FigureContract(26, 'fig26_ch05_open_asr_frontier.png', 'quant', 'scripts/make_quant_part1.py', 'ch05', 'codes/chapters/ch05/reports/figure26_ch05_open_asr_frontier.json', None, tuple(sorted((*PART1_INPUTS, *ASR_TABLE_INPUTS)))),
    FigureContract(27, 'fig27_ch05_rnnt_streaming_latency.png', 'quant', 'scripts/make_quant_part1.py', 'ch05', 'codes/chapters/ch05/reports/figure27_ch05_rnnt_streaming_latency.json', None, PART1_INPUTS),
    FigureContract(28, 'fig28_ch05_post_asr_stabilizer.png', 'quant', 'scripts/make_quant_part1.py', 'ch05', 'codes/chapters/ch05/reports/figure28_ch05_post_asr_stabilizer.json', 2026, PART1_INPUTS),
    FigureContract(29, 'fig29_ch05_s2st_waitk_lagging.png', 'quant', 'scripts/make_quant_part1.py', 'ch05', 'codes/chapters/ch05/reports/figure29_ch05_s2st_waitk_lagging.json', None, PART1_INPUTS),
    FigureContract(30, 'fig30_ch06_ar_tts_entropy_loop.png', 'quant', 'scripts/make_quant_part1.py', 'ch06', 'codes/chapters/ch06/reports/figure30_ch06_ar_tts_entropy_loop.json', 2026, PART1_INPUTS),
    FigureContract(31, 'fig31_ch06_otcfm_nfe_tradeoff.png', 'quant', 'scripts/make_quant_part1.py', 'ch06', 'codes/chapters/ch06/reports/figure31_ch06_otcfm_nfe_tradeoff.json', None, PART1_INPUTS),
    FigureContract(32, 'fig32_ch06_cfg_formant_overshoot.png', 'quant', 'scripts/make_quant_part1.py', 'ch06', 'codes/chapters/ch06/reports/figure32_ch06_cfg_formant_overshoot.json', None, PART1_INPUTS),
    FigureContract(33, 'fig33_ch06_seed_tts_frontier.png', 'quant', 'scripts/make_quant_part1.py', 'ch06', 'codes/chapters/ch06/reports/figure33_ch06_seed_tts_frontier.json', None, PART1_INPUTS),
    FigureContract(34, 'fig34_ch06_capt_gop_scoring.png', 'quant', 'scripts/make_quant_part1.py', 'ch06', 'codes/chapters/ch06/reports/figure34_ch06_capt_gop_scoring.json', None, tuple(sorted((*PART1_INPUTS, 'codes/chapters/ch06/core/tts_align_prosody.py')))),
    FigureContract(35, 'fig35_ch07_clap_infonce_matrix.png', 'quant', 'scripts/make_quant_part1.py', 'ch07', 'codes/chapters/ch07/reports/figure35_ch07_clap_infonce_matrix.json', None, PART1_INPUTS),
    FigureContract(36, 'fig36_ch07_mmau_mmar_leaderboard.png', 'quant', 'scripts/make_quant_part1.py', 'ch07', 'codes/chapters/ch07/reports/figure36_ch07_mmau_mmar_leaderboard.json', None, PART1_INPUTS),
    FigureContract(37, 'fig37_ch07_ser_prosody_confusion.png', 'quant', 'scripts/make_quant_part1.py', 'ch07', 'codes/chapters/ch07/reports/figure37_ch07_ser_prosody_confusion.json', 2026, PART1_INPUTS),
    FigureContract(38, 'fig38_ch07_audio_cot_inverted_scaling.png', 'quant', 'scripts/make_quant_part1.py', 'ch07', 'codes/chapters/ch07/reports/figure38_ch07_audio_cot_inverted_scaling.json', None, PART1_INPUTS),
    FigureContract(39, 'fig39_ch07_mech_interp_probing_sae.png', 'quant', 'scripts/make_quant_part1.py', 'ch07', 'codes/chapters/ch07/reports/figure39_ch07_mech_interp_probing_sae.json', None, PART1_INPUTS),
    FigureContract(41, 'fig41_ch08_otcfm_vs_curved_dit.png', 'quant', 'scripts/make_quant_part1.py', 'ch08', 'codes/chapters/ch08/reports/figure41_ch08_otcfm_vs_curved_dit.json', None, PART1_INPUTS),
    FigureContract(40, 'fig40_ch08_dual_cfg_pareto.png', 'quant', 'scripts/make_quant_part1.py', 'ch08', 'codes/chapters/ch08/reports/figure40_ch08_dual_cfg_pareto.json', None, PART1_INPUTS),
    FigureContract(42, 'fig42_ch08_music_longform_drift.png', 'quant', 'scripts/make_quant_part1.py', 'ch08', 'codes/chapters/ch08/reports/figure42_ch08_music_longform_drift.json', 2026, PART1_INPUTS),
    FigureContract(43, 'fig43_ch08_av_sync_offset_curve.png', 'quant', 'scripts/make_quant_part1.py', 'ch08', 'codes/chapters/ch08/reports/figure43_ch08_av_sync_offset_curve.json', None, PART1_INPUTS),
    FigureContract(44, 'fig44_ch08_sam_audio_stem_snr.png', 'quant', 'scripts/make_quant_part1.py', 'ch08', 'codes/chapters/ch08/reports/figure44_ch08_sam_audio_stem_snr.json', 2026, PART1_INPUTS),
    FigureContract(45, 'fig45_ch09_trp_human_gap_hist.png', 'quant', 'scripts/make_quant_part2.py', 'ch11', 'codes/chapters/ch11/reports/figure45_ch09_trp_human_gap_hist.json', 901, PART2_INPUTS),
    FigureContract(46, 'fig46_ch09_duplex_fsm_timeline.png', 'quant', 'scripts/make_quant_part2.py', 'ch11', 'codes/chapters/ch11/reports/figure46_ch09_duplex_fsm_timeline.json', None, PART2_INPUTS),
    FigureContract(47, 'fig47_ch09_vad_vs_eot_roc.png', 'quant', 'scripts/make_quant_part2.py', 'ch11', 'codes/chapters/ch11/reports/figure47_ch09_vad_vs_eot_roc.json', 903, PART2_INPUTS),
    FigureContract(48, 'fig48_ch09_personaplex_kv_prefill.png', 'quant', 'scripts/make_quant_part2.py', 'ch11', 'codes/chapters/ch11/reports/figure48_ch09_personaplex_kv_prefill.json', None, PART2_INPUTS),
    FigureContract(49, 'fig49_ch09_fullduplex_bench_frontier.png', 'quant', 'scripts/make_quant_part2.py', 'ch11', 'codes/chapters/ch11/reports/figure49_ch09_fullduplex_bench_frontier.json', None, PART2_SNAPSHOT_INPUTS),
    FigureContract(50, 'fig50_ch10_v2v_latency_waterfall.png', 'quant', 'scripts/make_quant_part2.py', 'ch12', 'codes/chapters/ch12/reports/figure50_ch10_v2v_latency_waterfall.json', 1002, PART2_INPUTS),
    FigureContract(51, 'fig51_ch10_plc_hfp_spectrum_loss.png', 'quant', 'scripts/make_quant_part2.py', 'ch12', 'codes/chapters/ch12/reports/figure51_ch10_plc_hfp_spectrum_loss.json', None, PART2_INPUTS),
    FigureContract(52, 'fig52_ch10_quadratic_billing_curves.png', 'quant', 'scripts/make_quant_part2.py', 'ch12', 'codes/chapters/ch12/reports/figure52_ch10_quadratic_billing_curves.json', None, PART2_SNAPSHOT_INPUTS),
    FigureContract(53, 'fig53_ch10_selfhost_breakeven_scale.png', 'quant', 'scripts/make_quant_part2.py', 'ch12', 'codes/chapters/ch12/reports/figure53_ch10_selfhost_breakeven_scale.json', None, PART2_SNAPSHOT_INPUTS),
    FigureContract(55, 'fig55_ch11_multistage_curriculum_mix.png', 'quant', 'scripts/make_quant_part2.py', 'ch09', 'codes/chapters/ch09/reports/figure55_ch11_multistage_curriculum_mix.json', None, PART2_INPUTS),
    FigureContract(54, 'fig54_ch11_emilia_data_funnel.png', 'quant', 'scripts/make_quant_part2.py', 'ch09', 'codes/chapters/ch09/reports/figure54_ch11_emilia_data_funnel.json', 2026, tuple(sorted((*PART2_INPUTS, 'codes/chapters/ch10/core/data_curriculum_mixer.py')))),
    FigureContract(56, 'fig56_ch11_grpo_zero_variance_collapse.png', 'quant', 'scripts/make_quant_part2.py', 'ch10', 'codes/chapters/ch10/reports/figure56_ch11_grpo_zero_variance_collapse.json', None, PART2_INPUTS),
    FigureContract(57, 'fig57_ch11_diffro_gumbel_temp.png', 'quant', 'scripts/make_quant_part2.py', 'ch10', 'codes/chapters/ch10/reports/figure57_ch11_diffro_gumbel_temp.json', 2026, PART2_INPUTS),
    FigureContract(58, 'fig58_ch11_duplexpo_fcdr_pareto.png', 'quant', 'scripts/make_quant_part2.py', 'ch10', 'codes/chapters/ch10/reports/figure58_ch11_duplexpo_fcdr_pareto.json', None, PART2_INPUTS),
    FigureContract(59, 'fig59_ch12_prefill_decode_roofline.png', 'quant', 'scripts/make_quant_part2.py', 'ch13', 'codes/chapters/ch13/reports/figure59_ch12_prefill_decode_roofline.json', None, PART2_INPUTS),
    FigureContract(60, 'fig60_ch12_voxserve_sm_partition.png', 'quant', 'scripts/make_quant_part2.py', 'ch13', 'codes/chapters/ch13/reports/figure60_ch12_voxserve_sm_partition.json', None, PART2_INPUTS),
    FigureContract(62, 'fig62_ch12_fewstep_distill_nfe.png', 'quant', 'scripts/make_quant_part2.py', 'ch13', 'codes/chapters/ch13/reports/figure62_ch12_fewstep_distill_nfe.json', None, PART2_INPUTS),
    FigureContract(63, 'fig63_ch12_dynamic_token_pruning.png', 'quant', 'scripts/make_quant_part2.py', 'ch13', 'codes/chapters/ch13/reports/figure63_ch12_dynamic_token_pruning.json', None, PART2_INPUTS),
    FigureContract(61, 'fig61_ch12_hetero_quant_tmimi.png', 'quant', 'scripts/make_quant_part2.py', 'ch13', 'codes/chapters/ch13/reports/figure61_ch12_hetero_quant_tmimi.json', None, PART2_INPUTS),
    FigureContract(64, 'fig64_ch12_edge_llamacpp_ram_latency.png', 'quant', 'scripts/make_quant_part2.py', 'ch13', 'codes/chapters/ch13/reports/figure64_ch12_edge_llamacpp_ram_latency.json', None, PART2_INPUTS),
    FigureContract(65, 'fig65_ch13_wer_normalizer_bias.png', 'quant', 'scripts/make_quant_part2.py', 'ch14', 'codes/chapters/ch14/reports/figure65_ch13_wer_normalizer_bias.json', None, PART2_INPUTS),
    FigureContract(66, 'fig66_ch13_proxy_vs_human_mos.png', 'quant', 'scripts/make_quant_part2.py', 'ch14', 'codes/chapters/ch14/reports/figure66_ch13_proxy_vs_human_mos.json', None, PART2_INPUTS),
    FigureContract(67, 'fig67_ch13_sota_pareto_2026_12.png', 'quant', 'scripts/make_quant_part2.py', 'ch14', 'codes/chapters/ch14/reports/figure67_ch13_sota_pareto_2026_12.json', None, tuple(sorted((*PART2_INPUTS, *ASR_TABLE_INPUTS)))),
    FigureContract(68, 'fig68_ch13_license_4layer_risk.png', 'quant', 'scripts/make_quant_part2.py', 'ch14', 'codes/chapters/ch14/reports/figure68_ch13_license_4layer_risk.json', None, PART2_LOCKFILE_INPUTS),
    FigureContract(69, 'fig69_ch14_se_asr_opd_oa.png', 'quant', 'scripts/make_quant_part2.py', 'ch15', 'codes/chapters/ch15/reports/figure69_ch14_se_asr_opd_oa.json', 1403, PART2_INPUTS),
    FigureContract(70, 'fig70_ch14_foa_spatial_collapse.png', 'quant', 'scripts/make_quant_part2.py', 'ch15', 'codes/chapters/ch15/reports/figure70_ch14_foa_spatial_collapse.json', 1408, PART2_INPUTS),
    FigureContract(71, 'fig71_ch14_hearing_aid_comb_wall.png', 'quant', 'scripts/make_quant_part2.py', 'ch15', 'codes/chapters/ch15/reports/figure71_ch14_hearing_aid_comb_wall.json', None, PART2_INPUTS),
    FigureContract(72, 'fig72_ch15_sigma_vae_posterior.png', 'quant', 'scripts/make_quant_part2.py', 'ch16', 'codes/chapters/ch16/reports/figure72_ch15_sigma_vae_posterior.json', None, PART2_INPUTS),
    FigureContract(73, 'fig73_ch15_masked_diffusion_steps.png', 'quant', 'scripts/make_quant_part2.py', 'ch16', 'codes/chapters/ch16/reports/figure73_ch15_masked_diffusion_steps.json', None, PART2_INPUTS),
    FigureContract(74, 'fig74_ch15_vrpo_block_diffusion.png', 'quant', 'scripts/make_quant_part2.py', 'ch16', 'codes/chapters/ch16/reports/figure74_ch15_vrpo_block_diffusion.json', None, PART2_INPUTS),
    FigureContract(75, 'fig75_ch16_voice_jailbreak_asr.png', 'quant', 'scripts/make_quant_part2.py', 'ch17', 'codes/chapters/ch17/reports/figure75_ch16_voice_jailbreak_asr.json', None, PART2_INPUTS),
    FigureContract(76, 'fig76_ch16_partial_spoof_tfl_iou.png', 'quant', 'scripts/make_quant_part2.py', 'ch17', 'codes/chapters/ch17/reports/figure76_ch16_partial_spoof_tfl_iou.json', 1606, PART2_INPUTS),
    FigureContract(77, 'fig77_ch16_watermark_codec_survival.png', 'quant', 'scripts/make_quant_part2.py', 'ch17', 'codes/chapters/ch17/reports/figure77_ch16_watermark_codec_survival.json', None, PART2_INPUTS),
    FigureContract(78, 'fig78_ch17_lipsync_itu_bt1359.png', 'quant', 'scripts/make_quant_part2.py', 'ch18', 'codes/chapters/ch18/reports/figure78_ch17_lipsync_itu_bt1359.json', None, PART2_INPUTS),
    FigureContract(79, 'fig79_ch17_audiovla_multiclock_control.png', 'quant', 'scripts/make_quant_part2.py', 'ch18', 'codes/chapters/ch18/reports/figure79_ch17_audiovla_multiclock_control.json', 1709, PART2_INPUTS),
    FigureContract(80, 'fig80_ch18_tonal_f0_collapse.png', 'quant', 'scripts/make_quant_part2.py', 'ch03', 'codes/chapters/ch03/reports/figure80_ch18_tonal_f0_collapse.json', 1802, PART2_INPUTS),
    FigureContract('80b', 'fig80b_ch18_codeswitch_bpe_lal.png', 'quant', 'scripts/make_quant_part2.py', 'ch05', 'codes/chapters/ch05/reports/figure80b_ch18_codeswitch_bpe_lal.json', None, PART2_INPUTS),
    FigureContract(81, 'fig81_ch18_stutter_vad_and_clinical_confound.png', 'quant', 'scripts/make_quant_part2.py', 'ch19', 'codes/chapters/ch19/reports/figure81_ch18_stutter_vad_and_clinical_confound.json', 1804, PART2_INPUTS),
    FigureContract(82, 'fig82_ch18_neuro_bio_domain_shift.png', 'quant', 'scripts/make_quant_part2.py', 'ch19', 'codes/chapters/ch19/reports/figure82_ch18_neuro_bio_domain_shift.json', None, PART2_INPUTS),
    FigureContract('82b', 'fig82b_ch18_industrial_dcase_shift.png', 'quant', 'scripts/make_quant_part2.py', 'ch19', 'codes/chapters/ch19/reports/figure82b_ch18_industrial_dcase_shift.json', 1814, PART2_INPUTS),
    FigureContract(83, 'fig83_appa_numerical_traps_error.png', 'quant', 'scripts/make_quant_part2.py', 'appendix_a', 'codes/chapters/appendix_a/reports/figure83_appa_numerical_traps_error.json', None, PART2_INPUTS),
    FigureContract(84, 'fig84_appb_fault_triage_latency_budget.png', 'quant', 'scripts/make_quant_part2.py', 'appendix_b', 'codes/chapters/appendix_b/reports/figure84_appb_fault_triage_latency_budget.json', 2026, PART2_INPUTS),
    FigureContract(85, 'fig85_appc_grpo_gspo_ratio_variance.png', 'quant', 'scripts/make_quant_part2.py', 'appendix_c', 'codes/chapters/appendix_c/reports/figure85_appc_grpo_gspo_ratio_variance.json', 2026, PART2_INPUTS),
    FigureContract(86, 'fig86_appc_ctmc_gg1_tail_latency.png', 'quant', 'scripts/make_quant_part2.py', 'appendix_c', 'codes/chapters/appendix_c/reports/figure86_appc_ctmc_gg1_tail_latency.json', 2026, PART2_INPUTS),
    FigureContract(87, 'fig87_appc_hessian_quant_sensitivity.png', 'quant', 'scripts/make_quant_part2.py', 'appendix_c', 'codes/chapters/appendix_c/reports/figure87_appc_hessian_quant_sensitivity.json', 2026, PART2_INPUTS),
    FigureContract(88, 'fig88_concept_gate_roadmap.png', 'concept', 'scripts/concept_part1.py', None, None, None, ('scripts/concept_part1.py',)),
    FigureContract(89, 'fig89_concept_stft_uncertainty.png', 'concept', 'scripts/concept_part1.py', None, None, None, ('scripts/concept_part1.py',)),
    FigureContract(90, 'fig90_concept_causal_gqa.png', 'concept', 'scripts/concept_part1.py', None, None, None, ('scripts/concept_part1.py',)),
    FigureContract(91, 'fig91_concept_rvq_fsq_geometry.png', 'concept', 'scripts/concept_part1.py', None, None, None, ('scripts/concept_part1.py',)),
    FigureContract(92, 'fig92_concept_otcfm_vs_diffusion.png', 'concept', 'scripts/concept_part1.py', None, None, None, ('scripts/concept_part1.py',)),
    FigureContract(93, 'fig93_concept_five_model_boundaries.png', 'concept', 'scripts/concept_part1.py', None, None, None, ('scripts/concept_part1.py',)),
    FigureContract(94, 'fig94_concept_six_paradigms_io.png', 'concept', 'scripts/concept_part1.py', None, None, None, ('scripts/concept_part1.py',)),
    FigureContract(95, 'fig95_concept_waveform_to_llm_chain.png', 'concept', 'scripts/concept_part1.py', None, None, None, ('scripts/concept_part1.py',)),
    FigureContract(96, 'fig96_concept_ssl_masking_hubert_beats.png', 'concept', 'scripts/concept_part1.py', None, None, None, ('scripts/concept_part1.py',)),
    FigureContract(97, 'fig97_concept_five_adapters.png', 'concept', 'scripts/concept_part1.py', None, None, None, ('scripts/concept_part1.py',)),
    FigureContract(98, 'fig98_concept_vq_ste_gradient.png', 'concept', 'scripts/concept_part1.py', None, None, None, ('scripts/concept_part1.py',)),
    FigureContract(99, 'fig99_concept_split_rvq_mimi.png', 'concept', 'scripts/concept_part1.py', None, None, None, ('scripts/concept_part1.py',)),
    FigureContract(100, 'fig100_concept_code2wav_vs_dit.png', 'concept', 'scripts/concept_part1.py', None, None, None, ('scripts/concept_part1.py',)),
    FigureContract(101, 'fig101_concept_four_ar_patterns.png', 'concept', 'scripts/concept_part1.py', None, None, None, ('scripts/concept_part1.py',)),
    FigureContract(102, 'fig102_concept_thinker_talker_qwen3.png', 'concept', 'scripts/concept_part1.py', None, None, None, ('scripts/concept_part1.py',)),
    FigureContract(103, 'fig103_concept_tmrope_3d_cube.png', 'concept', 'scripts/concept_part1.py', None, None, None, ('scripts/concept_part1.py',)),
    FigureContract(104, 'fig104_concept_llm_asr_pipeline.png', 'concept', 'scripts/concept_part2.py', None, None, None, ('scripts/concept_part2.py',)),
    FigureContract(105, 'fig105_concept_rnnt_lattice_stabilizer.png', 'concept', 'scripts/concept_part2.py', None, None, None, ('scripts/concept_part2.py',)),
    FigureContract(106, 'fig106_concept_sot_pit_diarization.png', 'concept', 'scripts/concept_part2.py', None, None, None, ('scripts/concept_part2.py',)),
    FigureContract(107, 'fig107_concept_ar_vs_cfm_maskgct.png', 'concept', 'scripts/concept_part2.py', None, None, None, ('scripts/concept_part2.py',)),
    FigureContract(108, 'fig108_concept_pre_tts_text_hygiene.png', 'concept', 'scripts/concept_part2.py', None, None, None, ('scripts/concept_part2.py',)),
    FigureContract(109, 'fig109_concept_podcast_dialogue_prosody.png', 'concept', 'scripts/concept_part2.py', None, None, None, ('scripts/concept_part2.py',)),
    FigureContract(110, 'fig110_concept_lalm_caption_aqa.png', 'concept', 'scripts/concept_part2.py', None, None, None, ('scripts/concept_part2.py',)),
    FigureContract(111, 'fig111_concept_inverted_scaling_mgrd.png', 'concept', 'scripts/concept_part2.py', None, None, None, ('scripts/concept_part2.py',)),
    FigureContract(112, 'fig112_concept_audio_sae_patching.png', 'concept', 'scripts/concept_part2.py', None, None, None, ('scripts/concept_part2.py',)),
    FigureContract(113, 'fig113_concept_adaln_zero_dit.png', 'concept', 'scripts/concept_part2.py', None, None, None, ('scripts/concept_part2.py',)),
    FigureContract(114, 'fig114_concept_joint_av_ltx2.png', 'concept', 'scripts/concept_part2.py', None, None, None, ('scripts/concept_part2.py',)),
    FigureContract(115, 'fig115_concept_sam_audio_dual_stem.png', 'concept', 'scripts/concept_part2.py', None, None, None, ('scripts/concept_part2.py',)),
    FigureContract(116, 'fig116_concept_l0_l3_duplex_levels.png', 'concept', 'scripts/concept_part3.py', None, None, None, ('scripts/concept_part3.py',)),
    FigureContract(117, 'fig117_concept_moshi_minicpm_tdm.png', 'concept', 'scripts/concept_part3.py', None, None, None, ('scripts/concept_part3.py',)),
    FigureContract(118, 'fig118_concept_backchannel_vs_bargein.png', 'concept', 'scripts/concept_part3.py', None, None, None, ('scripts/concept_part3.py',)),
    FigureContract(119, 'fig119_concept_gander_dual_brain.png', 'concept', 'scripts/concept_part3.py', None, None, None, ('scripts/concept_part3.py',)),
    FigureContract(120, 'fig120_concept_bargein_rollback_state.png', 'concept', 'scripts/concept_part3.py', None, None, None, ('scripts/concept_part3.py',)),
    FigureContract(121, 'fig121_concept_voice_agent_4tier_qa.png', 'concept', 'scripts/concept_part3.py', None, None, None, ('scripts/concept_part3.py',)),
    FigureContract(122, 'fig122_concept_five_stage_training.png', 'concept', 'scripts/concept_part3.py', None, None, None, ('scripts/concept_part3.py',)),
    FigureContract(123, 'fig123_concept_audio_rl_taxonomy.png', 'concept', 'scripts/concept_part3.py', None, None, None, ('scripts/concept_part3.py',)),
    FigureContract(124, 'fig124_concept_duplexpo_mgrd_windows.png', 'concept', 'scripts/concept_part3.py', None, None, None, ('scripts/concept_part3.py',)),
    FigureContract(125, 'fig125_concept_disaggregated_serving.png', 'concept', 'scripts/concept_part3.py', None, None, None, ('scripts/concept_part3.py',)),
    FigureContract(126, 'fig126_concept_hetero_quant_3subsystems.png', 'concept', 'scripts/concept_part3.py', None, None, None, ('scripts/concept_part3.py',)),
    FigureContract(127, 'fig127_concept_llamacpp_omni_sliding_kv.png', 'concept', 'scripts/concept_part3.py', None, None, None, ('scripts/concept_part3.py',)),
    FigureContract(128, 'fig128_concept_four_eval_redlines.png', 'concept', 'scripts/concept_part3.py', None, None, None, ('scripts/concept_part3.py',)),
    FigureContract(129, 'fig129_concept_selection_decision_tree.png', 'concept', 'scripts/concept_part3.py', None, None, None, ('scripts/concept_part3.py',)),
    FigureContract(130, 'fig130_concept_array_to_omni_bridge.png', 'concept', 'scripts/concept_part4.py', None, None, None, ('scripts/concept_part4.py',)),
    FigureContract(131, 'fig131_concept_foa_so3_sing_sensing.png', 'concept', 'scripts/concept_part4.py', None, None, None, ('scripts/concept_part4.py',)),
    FigureContract(132, 'fig132_concept_continuous_lm_calm_vibevoice.png', 'concept', 'scripts/concept_part4.py', None, None, None, ('scripts/concept_part4.py',)),
    FigureContract(133, 'fig133_concept_discrete_diffusion_diffa.png', 'concept', 'scripts/concept_part4.py', None, None, None, ('scripts/concept_part4.py',)),
    FigureContract(134, 'fig134_concept_audio_attack_defense_stack.png', 'concept', 'scripts/concept_part4.py', None, None, None, ('scripts/concept_part4.py',)),
    FigureContract(135, 'fig135_concept_latent_watermark_compliance.png', 'concept', 'scripts/concept_part4.py', None, None, None, ('scripts/concept_part4.py',)),
    FigureContract(136, 'fig136_concept_avatar_multiclock_sync.png', 'concept', 'scripts/concept_part4.py', None, None, None, ('scripts/concept_part4.py',)),
    FigureContract(137, 'fig137_concept_voice_gui_audiovla.png', 'concept', 'scripts/concept_part4.py', None, None, None, ('scripts/concept_part4.py',)),
    FigureContract(138, 'fig138_concept_four_domain_shift_axes.png', 'concept', 'scripts/concept_part4.py', None, None, None, ('scripts/concept_part4.py',)),
    FigureContract(139, 'fig139_concept_neuro_sparc_bioacoustics.png', 'concept', 'scripts/concept_part4.py', None, None, None, ('scripts/concept_part4.py',)),
    FigureContract(140, 'fig140_concept_tensor_axis_bridge.png', 'concept', 'scripts/concept_part4.py', None, None, None, ('scripts/concept_part4.py',)),
    FigureContract(141, 'fig141_concept_six_layer_triage_map.png', 'concept', 'scripts/concept_part4.py', None, None, None, ('scripts/concept_part4.py',)),
    FigureContract(142, 'fig142_concept_gate3_math_unification.png', 'concept', 'scripts/concept_part4.py', None, None, None, ('scripts/concept_part4.py',)),
    FigureContract(143, 'fig143_concept_quickstart_tracks_map.png', 'concept', 'scripts/concept_part5.py', None, None, None, ('scripts/concept_part5.py',)),
    FigureContract(144, 'fig144_concept_ctc_trellis_collapse.png', 'concept', 'scripts/concept_part5.py', None, None, None, ('scripts/concept_part5.py',)),
    FigureContract(145, 'fig145_concept_conv1d_causal_padding.png', 'concept', 'scripts/concept_part5.py', None, None, None, ('scripts/concept_part5.py',)),
    FigureContract(146, 'fig146_concept_interleaved_ar_strip.png', 'concept', 'scripts/concept_part5.py', None, None, None, ('scripts/concept_part5.py',)),
    FigureContract(147, 'fig147_concept_masked_otcfm_sway_cfg.png', 'concept', 'scripts/concept_part5.py', None, None, None, ('scripts/concept_part5.py',)),
    FigureContract(148, 'fig148_concept_packing_block_diag_mask.png', 'concept', 'scripts/concept_part5.py', None, None, None, ('scripts/concept_part5.py',)),
    FigureContract(149, 'fig149_concept_webrtc_udp_vs_tcp_hol.png', 'concept', 'scripts/concept_part5.py', None, None, None, ('scripts/concept_part5.py',)),
    FigureContract(150, 'fig150_concept_aec_loop_vap_heatmap.png', 'concept', 'scripts/concept_part5.py', None, None, None, ('scripts/concept_part5.py',)),
    FigureContract(151, 'fig151_concept_grpo_vs_gspo_moe_routing.png', 'concept', 'scripts/concept_part5.py', None, None, None, ('scripts/concept_part5.py',)),
    FigureContract(152, 'fig152_concept_hybrid_deltanet_kv_budget.png', 'concept', 'scripts/concept_part5.py', None, None, None, ('scripts/concept_part5.py',)),
    FigureContract(153, 'fig153_concept_binaural_itd_ild_cone.png', 'concept', 'scripts/concept_part5.py', None, None, None, ('scripts/concept_part5.py',)),
    FigureContract(154, 'fig154_concept_psychoacoustic_masking_tdcf.png', 'concept', 'scripts/concept_part5.py', None, None, None, ('scripts/concept_part5.py',)),
    FigureContract(155, 'fig155_ch09_scaling_laws_bit_penalty.png', 'quant', 'scripts/make_quant_part2.py', 'ch09', 'codes/chapters/ch09/reports/figure155_ch09_scaling_laws_bit_penalty.json', None, PART2_INPUTS),
    FigureContract(156, 'fig156_ch09_lsh_scurve_synthetic_collapse.png', 'quant', 'scripts/make_quant_part2.py', 'ch09', 'codes/chapters/ch09/reports/figure156_ch09_lsh_scurve_synthetic_collapse.json', None, PART2_INPUTS),
    FigureContract(157, 'fig157_ch10_dpo_duration_bias_simpo_kto.png', 'quant', 'scripts/make_quant_part2.py', 'ch10', 'codes/chapters/ch10/reports/figure157_ch10_dpo_duration_bias_simpo_kto.json', None, PART2_INPUTS),
    FigureContract(158, 'fig158_ch10_rl_gate_dapo_sapo_cispo.png', 'quant', 'scripts/make_quant_part2.py', 'ch10', 'codes/chapters/ch10/reports/figure158_ch10_rl_gate_dapo_sapo_cispo.json', None, PART2_INPUTS),
    FigureContract(159, 'fig159_ch11_vad_schmitt_empty_feasible.png', 'quant', 'scripts/make_quant_part2.py', 'ch11', 'codes/chapters/ch11/reports/figure159_ch11_vad_schmitt_empty_feasible.json', None, PART2_INPUTS),
    FigureContract(160, 'fig160_ch14_bt_elo_ci_fad_inf.png', 'quant', 'scripts/make_quant_part2.py', 'ch14', 'codes/chapters/ch14/reports/figure160_ch14_bt_elo_ci_fad_inf.json', 2026, PART2_INPUTS),
    FigureContract(161, 'fig161_ch07_event_counting_polyphonic_blindspot.png', 'quant', 'scripts/make_quant_part2.py', 'ch07', 'codes/chapters/ch07/reports/figure161_ch07_event_counting_polyphonic_blindspot.json', 2026, PART2_INPUTS),
    FigureContract(162, 'fig162_ch15_gen_se_hallucination_urgent.png', 'quant', 'scripts/make_quant_part2.py', 'ch15', 'codes/chapters/ch15/reports/figure162_ch15_gen_se_hallucination_urgent.json', 1405, PART2_INPUTS),
    FigureContract(163, 'fig163_ch17_mcadams_zplane_privacy_pareto.png', 'quant', 'scripts/make_quant_part2.py', 'ch17', 'codes/chapters/ch17/reports/figure163_ch17_mcadams_zplane_privacy_pareto.json', None, PART2_INPUTS),
    FigureContract(164, 'fig164_ch18_avatar_drift_and_paradigms.png', 'quant', 'scripts/make_quant_part2.py', 'ch18', 'codes/chapters/ch18/reports/figure164_ch18_avatar_drift_and_paradigms.json', None, PART2_INPUTS),
    FigureContract(165, 'fig165_concept_quickstart_lab_pipeline.png', 'concept', 'scripts/concept_part5.py', None, None, None, ('scripts/concept_part5.py',)),
    FigureContract(166, 'fig166_concept_multistream_sft_mask_antiforget.png', 'concept', 'scripts/concept_part5.py', None, None, None, ('scripts/concept_part5.py',)),
    FigureContract(167, 'fig167_concept_block_diffusion_kv_masks.png', 'concept', 'scripts/concept_part5.py', None, None, None, ('scripts/concept_part5.py',)),
)

from scripts.figure_dependencies import chart_inputs

FIGURE_CONTRACTS = tuple(
    replace(c, expected_inputs=tuple(sorted(set(c.expected_inputs) | set(chart_inputs(ROOT, c.filename)))))
    if c.source_script == "scripts/make_quant_part2.py" else
    replace(c, expected_inputs=(*c.expected_inputs, "scripts/quant_style.py"))
    if c.kind == "concept" else c
    for c in FIGURE_CONTRACTS
)
QUANT_CONTRACTS: tuple[FigureContract, ...] = tuple(
    c for c in FIGURE_CONTRACTS if c.kind == "quant"
)
CONCEPT_CONTRACTS: tuple[FigureContract, ...] = tuple(
    c for c in FIGURE_CONTRACTS if c.kind == "concept"
)
CONTRACTS_BY_NUMBER: dict[FigureNumber, FigureContract] = {
    c.number: c for c in FIGURE_CONTRACTS
}
CONTRACTS_BY_FILENAME: dict[str, FigureContract] = {
    c.filename: c for c in FIGURE_CONTRACTS
}
EXPECTED_TOTAL_FIGURES = len(FIGURE_CONTRACTS)
EXPECTED_QUANT_FIGURES = len(QUANT_CONTRACTS)
EXPECTED_CONCEPT_FIGURES = len(CONCEPT_CONTRACTS)
EXPECTED_REPORT_COUNT = len(QUANT_CONTRACTS)


def _fig_tag(number: FigureNumber) -> str:
    """Format an integer or split-string figure identifier (e.g. 0 -> 'fig00', '57b' -> 'fig57b')."""
    return f"fig{number:02d}" if isinstance(number, int) else f"fig{number}"


# ---------------------------------------------------------------------------
# Strict Comparison, Hashing, and Schema Helpers
# ---------------------------------------------------------------------------


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _close(
    actual: Any,
    expected: Any,
    label: str = "value",
    *,
    rtol: float = 1e-6,
    atol: float = 1e-8,
) -> None:
    """Compare typed finite scalars/containers; booleans and ints stay strict."""
    if isinstance(expected, dict):
        if type(actual) is not dict or actual.keys() != expected.keys():
            raise ValueError(f"{label}: dict keys differ")
        for key, value in expected.items():
            _close(actual[key], value, f"{label}/{key}", rtol=rtol, atol=atol)
    elif isinstance(expected, (list, tuple)):
        if type(actual) is not list or len(actual) != len(expected):
            raise ValueError(f"{label}: list length differs")
        for idx, (left, right) in enumerate(zip(actual, expected)):
            _close(left, right, f"{label}[{idx}]", rtol=rtol, atol=atol)
    elif type(expected) is float:
        if (
            type(actual) is not float
            or not math.isfinite(actual)
            or not math.isclose(actual, expected, rel_tol=rtol, abs_tol=atol)
        ):
            raise ValueError(
                f"{label}: expected {expected!r} (rtol={rtol}, atol={atol}), got {actual!r}"
            )
    elif type(actual) is not type(expected) or actual != expected:
        raise ValueError(f"{label}: expected {expected!r}, got {actual!r}")


def _finite_tree(value: Any, label: str = "report") -> None:
    """Recursively enforce finite floats, string keys, and valid JSON scalars."""
    if isinstance(value, dict):
        for key, item in value.items():
            if type(key) is not str:
                raise ValueError(f"{label}: non-string dict key {key!r}")
            _finite_tree(item, f"{label}/{key}")
    elif isinstance(value, list):
        for idx, item in enumerate(value):
            _finite_tree(item, f"{label}[{idx}]")
    elif type(value) is float:
        if not math.isfinite(value):
            raise ValueError(f"{label}: non-finite float {value!r}")
    elif value is not None and type(value) not in (str, bool, int):
        raise ValueError(f"{label}: invalid JSON value type {type(value).__name__}")


def _extract_numeric_schema(value: Any) -> dict[str, frozenset[str]]:
    """Collect exact numeric/bool leaf type signatures across a metrics tree."""
    actual: dict[str, set[str]] = {}

    def visit(node: Any, path: str) -> None:
        if isinstance(node, dict):
            for key, item in node.items():
                visit(item, f"{path}/{key}")
        elif isinstance(node, list):
            for item in node:
                visit(item, f"{path}/*")
        elif type(node) in (bool, int, float):
            code = {bool: "b", int: "i", float: "f"}[type(node)]
            actual.setdefault(path, set()).add(code)

    visit(value, "")
    return {path: frozenset(codes) for path, codes in actual.items()}


def _check_numeric_schema(number: FigureNumber, metrics: dict[str, Any]) -> int:
    """Verify exact numeric field paths and bool/int/float types for a report."""
    tag = _fig_tag(number)
    expected = _REPORT_NUMERIC_SCHEMAS.get(number)
    if expected is None:
        raise ValueError(f"{tag}: missing hardcoded numeric schema baseline")
    actual = _extract_numeric_schema(metrics)
    if actual != expected:
        missing = sorted(expected.keys() - actual.keys())
        extra = sorted(actual.keys() - expected.keys())
        wrong = sorted(
            p for p in actual.keys() & expected.keys() if actual[p] != expected[p]
        )
        raise ValueError(
            f"{tag} numeric schema differs: "
            f"missing={missing[:5]}, extra={extra[:5]}, wrong_types={wrong[:5]}"
        )
    return len(expected)


_QUICKSTART_DEMO_REL = "codes/chapters/ch00/quickstart_demo.py"
_PRE_CLI_QUICKSTART_FILE_SHA256 = "d23810d37333cf0eca076ed5ded3befb05ae08d813d392929623b8384f91cd5e"
_POST_CLI_QUICKSTART_FILE_SHA256 = "38ec70e74f5e78faac83820a7ca1724d4f0f51c1571602a140a3a17c60639303"

_PINNED_QUICKSTART_IMPORTS: frozenset[str] = frozenset({
    "ImportFrom(module='__future__', names=[alias(name='annotations', asname=None)], level=0)",
    "Import(names=[alias(name='argparse', asname=None)])",
    "ImportFrom(module='pathlib', names=[alias(name='Path', asname=None)], level=0)",
    "Import(names=[alias(name='sys', asname=None)])",
    "Import(names=[alias(name='numpy', asname='np')])",
    "ImportFrom(module='codes.chapters.ch00.core.math_foundations', names=[alias(name='log_mel_spectrogram', asname=None), alias(name='rvq_encode_decode', asname=None)], level=0)",
})

_PINNED_QUICKSTART_FUNC_SHAS: dict[str, str] = {
    "synthesize_vowel_sequence": "c77b15e4ed9bd92d76a15b098e7b45c5ef7214d96ab404c8642400bdaf203b0f",
    "_fit_kmeans_deterministic": "671b33837032873de3cd550eb1cd890d3317597ecf3c6703f76e77a1b966ae80",
    "run_quickstart": "86f0a44449be9a42e8e9697346d4facc38a89792c76b75c87bb6703b84a53deb",
    "build_parser": "502531a7130694d6b1d827caa76fd301368a4b25cf8c870d6c380f3dc39bd71d",
    "_print_report": "9c8ec0b31a7665a317d2fa6fb1978f3b458babdbe2f74ffad7e2f06c2dbca65b",
    "main": "2e685637f1fa3fcd1714d5c2b302a82c5b4a90c04236c16f5191eb453fe8a3d2",
}

_PINNED_QUICKSTART_IF_SHAS: frozenset[str] = frozenset({
    "e5e404a9a0401006ae764ecc7bcc09996788cd85091248e5659fab09c810fcf4",
    "ee9b3efc12d4a7b4d328c967fa852d35a4c19d4ef994fe95fe62d21d8c022d98",
})


def _canonical_ast_repr(node: Any) -> str:
    """Version-normalized AST dump identical across Python 3.10 through 3.13+."""
    import ast

    if isinstance(node, ast.AST):
        parts: list[str] = []
        for field in node._fields:
            val = getattr(node, field)
            if field == "type_params" and val == []:
                continue
            parts.append(f"{field}={_canonical_ast_repr(val)}")
        return f"{node.__class__.__name__}({', '.join(parts)})"
    if isinstance(node, list):
        return "[" + ", ".join(_canonical_ast_repr(item) for item in node) + "]"
    return repr(node)


def _quickstart_module_matches_pinned_ast(path: Path) -> bool:
    """Fail-closed whole-module AST allowlist verifier for quickstart_demo.py.

    Every top-level node (imports, undecorated functions, and bootstrap/__main__
    guards) must match its exact hardcoded canonical AST digest with zero extra,
    duplicate, decorated, or mutated statements permitted.
    """
    import ast

    checked = validate_parent_chain(path)
    try:
        tree = ast.parse(checked.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, SyntaxError):
        return False

    seen_imports: set[str] = set()
    seen_funcs: set[str] = set()
    seen_ifs: set[str] = set()

    for idx, node in enumerate(tree.body):
        if (
            idx == 0
            and isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        ):
            continue
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            imp_repr = _canonical_ast_repr(node)
            if imp_repr not in _PINNED_QUICKSTART_IMPORTS or imp_repr in seen_imports:
                return False
            seen_imports.add(imp_repr)
            continue
        if isinstance(node, ast.FunctionDef):
            if node.decorator_list or node.name in seen_funcs:
                return False
            expected_sha = _PINNED_QUICKSTART_FUNC_SHAS.get(node.name)
            if expected_sha is None:
                return False
            actual_sha = hashlib.sha256(_canonical_ast_repr(node).encode("utf-8")).hexdigest()
            if actual_sha != expected_sha:
                return False
            seen_funcs.add(node.name)
            continue
        if isinstance(node, ast.If):
            if_sha = hashlib.sha256(_canonical_ast_repr(node).encode("utf-8")).hexdigest()
            if if_sha not in _PINNED_QUICKSTART_IF_SHAS or if_sha in seen_ifs:
                return False
            seen_ifs.add(if_sha)
            continue
        return False

    return (
        seen_imports == _PINNED_QUICKSTART_IMPORTS
        and seen_funcs == set(_PINNED_QUICKSTART_FUNC_SHAS)
        and seen_ifs == _PINNED_QUICKSTART_IF_SHAS
    )


_quickstart_kernel_matches_pinned_ast = _quickstart_module_matches_pinned_ast


_PRE_PHASE2_BOOK_MANIFEST_SHA256 = "935ddf0be75cec661ca4dee67a632e3cfb137533fa92307b0f641580cbfc35c6"
_V3_BOOK_MANIFEST_SHA256 = "17d4e4e999678bf4e6ad11eb24a7c0969b26b64e08baed906d296cf1ded6dadd"
_PINNED_EMBEDDED_BOOK_MANIFEST_SHA256S = frozenset({
    _PRE_PHASE2_BOOK_MANIFEST_SHA256,
    _V3_BOOK_MANIFEST_SHA256,
})
_PINNED_BOOK_MANIFEST_ASR_SLICE_SHA256 = "799a56e1e5e80bb60ab3ed792a1787b4519e431592acf49165920b8f34a6ebe3"
_VALID_MANIFEST_CODE_PKG_RE = re.compile(r"^(?:ch[0-9]{2}|appendix_[abc])$")

# Fail-closed (embedded_sha256, live_file_sha256, canonical_ast_sha256) allowlist
# for CLI-renumbered generator input facades whose numerical/figure AST is unchanged.
_PINNED_BATCH3_CLI_RENUMBERED_INPUTS: dict[str, tuple[str, str, str]] = {
    "codes/chapters/ch00/cli_runner.py": (
        "18c2d3d1c81bac6f12a0c049e11330e7ebe3a1fb55bb9a9285878832a2283909",
        "c2dcd3931836664fa768d0fcfae0d799dffca196a11bee4e7dc5233b8835187c",
        "fafe832be5e31d174b196098ba48249a047182eadf786a81358fb30323892435",
    ),
    "codes/chapters/appendix_c/verify_gate3.py": (
        "8773b0436c969898267cf45e2a27726800e191a14fd3bda04a63264183cbf9e8",
        "096ae64a3acbaab9774b8b431a721b25ab63b9f48157bdee59ff15c019432288",
        "814c8e27cd5ed11d4e3325930d22fa1e7b4116e849d6db019a5d8d932d840d2a",
    ),
    "codes/chapters/ch10/chapter10_experiments.py": (
        "06ec92bda9577ddc114a33bea30f3e503b27f26f5d4810a2abb568ebf50d59c8",
        "d9696b9195ef682352a8034d5fd98fd40aabf8d9e0e23b9d35a6edc86d18e57a",
        "c4f129fd1bd1aec770d90aaf32af567cf53eb192dffbe66bc2b6af208aa667b0",
    ),
    "codes/chapters/ch13/chapter13_experiments.py": (
        "b90b9410c7d8750491e5c543112f3bda054fc11d1552967bca299ef70549c2ac",
        "92a2864e65b98e806949f3d228fa6a33135f1240193cd11898160c884246496b",
        "23da98cca00a501ffec91a14886349821fd3be5a6be073b307708f4a6c678fb5",
    ),
    "codes/chapters/ch14/chapter14_experiments.py": (
        "44edf68605db05b40ec28d6de2e1d32b0620138ea59e667ecc9f4fdc51098221",
        "77858542ad3ab769fa7e0b3b5ac78fb06e85c639261538b2ffadb09b96ae6590",
        "cbb3273df2d4d807972fb034e70cf0494440081ec64b7217c7ff0175c521ed3e",
    ),
    "codes/chapters/ch15/chapter15_experiments.py": (
        "f258c8d03e0cab28b70c181d020932b5b001cae792b3c88528061fbe02875768",
        "1bde2a31919d7255d05ef86e38b66356efeec0942aff6138a2c8e1c9d5ca4c53",
        "0fa38c7d92bdb453a27eabd3a7c87225cbdce64406e681180fb350f22c02a604",
    ),
}


def _whole_module_matches_pinned_ast(path: Path, expected_ast_sha256: str) -> bool:
    """Fail-closed whole-module canonical AST verifier for CLI-renumbered generator inputs."""
    import ast

    checked = validate_parent_chain(path)
    try:
        tree = ast.parse(checked.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, SyntaxError):
        return False
    actual_sha = hashlib.sha256(_canonical_ast_repr(tree).encode("utf-8")).hexdigest()
    return actual_sha == expected_ast_sha256


def _book_manifest_matches_pinned_asr_slice(path: Path) -> bool:
    """Fail-closed semantic verifier for book_manifest.json on ASR_TABLE_INPUTS figures (fig26/fig67).

    Requires strict JSON validity, exact SHA-256 invariance of denylisted_arxiv_ids,
    retired_acronyms, and figures registry relative to Phase 1 baseline, plus valid
    chapter schema (including code_pkg) on every chapter entry.
    """
    checked = validate_parent_chain(path)
    try:
        manifest = strict_json_loads(checked.read_bytes())
    except (OSError, UnicodeDecodeError, ValueError):
        return False
    if type(manifest) is not dict:
        return False
    chapters = manifest.get("chapters")
    if not isinstance(chapters, list) or not chapters:
        return False
    seen_ids: set[str] = set()
    seen_files: set[str] = set()
    repo_root = checked.parent.parent if checked.parent.name == "scripts" else None
    for ch in chapters:
        if type(ch) is not dict or "id" not in ch or "file" not in ch or "html" not in ch or "code_pkg" not in ch:
            return False
        cid, cfile, chtml = ch["id"], ch["file"], ch["html"]
        if (
            type(cid) is not str
            or not cid
            or cid in seen_ids
            or type(cfile) is not str
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*\.md", cfile)
            or ".." in cfile
            or cfile in seen_files
            or type(chtml) is not str
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*\.html", chtml)
            or ".." in chtml
        ):
            return False
        seen_ids.add(cid)
        seen_files.add(cfile)
        pkg = ch["code_pkg"]
        if pkg is not None:
            if type(pkg) is not str or not _VALID_MANIFEST_CODE_PKG_RE.fullmatch(pkg):
                return False
            if repo_root is not None and (repo_root / "codes" / "chapters").is_dir():
                if not (repo_root / "codes" / "chapters" / pkg).is_dir():
                    return False
    figures = manifest.get("figures")
    if not isinstance(figures, list) or not figures:
        return False
    v4_arch = manifest.get("v4_architecture")
    v4_active = isinstance(v4_arch, dict) and v4_arch.get("active") is True
    allowed_figure_chapters: set[str] = set(seen_files)
    if v4_active:
        for rpath in (
            checked.parent / "legacy_redirects.json",
            ROOT / "scripts" / "legacy_redirects.json",
        ):
            if rpath.is_file():
                try:
                    rdata = strict_json_loads(rpath.read_bytes())
                except (OSError, UnicodeDecodeError, ValueError):
                    rdata = None
                if isinstance(rdata, dict) and isinstance(rdata.get("redirects"), dict):
                    for old_html in rdata["redirects"]:
                        if isinstance(old_html, str) and old_html.endswith(".html"):
                            allowed_figure_chapters.add(old_html[:-5] + ".md")
                break
    projected_figures: list[dict[str, object]] = []
    for fig in figures:
        if type(fig) is not dict:
            return False
        fchap = fig.get("chapter")
        if (
            type(fchap) is not str
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*\.md", fchap)
            or ".." in fchap
            or fchap not in allowed_figure_chapters
        ):
            return False
        projected_figures.append({k: v for k, v in fig.items() if k != "chapter"})
    slice_obj = {
        "denylisted_arxiv_ids": manifest.get("denylisted_arxiv_ids"),
        "retired_acronyms": manifest.get("retired_acronyms"),
        "figures": projected_figures,
    }
    slice_bytes = json.dumps(slice_obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(slice_bytes).hexdigest() == _PINNED_BOOK_MANIFEST_ASR_SLICE_SHA256


def _generator_input_matches(
    rel_path: str,
    embedded_sha: str,
    full_path: Path,
    sha_cache: dict[Path, str] | None,
) -> tuple[bool, str]:
    live_dep_sha = _sha256_file(full_path, sha_cache)
    if embedded_sha == live_dep_sha:
        return True, live_dep_sha
    if (
        rel_path == _QUICKSTART_DEMO_REL
        and embedded_sha == _PRE_CLI_QUICKSTART_FILE_SHA256
        and live_dep_sha == _POST_CLI_QUICKSTART_FILE_SHA256
        and _quickstart_module_matches_pinned_ast(full_path)
    ):
        return True, live_dep_sha
    if (
        rel_path == BOOK_MANIFEST_REL
        and embedded_sha in _PINNED_EMBEDDED_BOOK_MANIFEST_SHA256S
        and _book_manifest_matches_pinned_asr_slice(full_path)
    ):
        return True, live_dep_sha
    pinned_cli_entry = _PINNED_BATCH3_CLI_RENUMBERED_INPUTS.get(rel_path)
    if (
        pinned_cli_entry is not None
        and embedded_sha == pinned_cli_entry[0]
        and live_dep_sha == pinned_cli_entry[1]
        and _whole_module_matches_pinned_ast(full_path, pinned_cli_entry[2])
    ):
        return True, live_dep_sha
    return False, live_dep_sha


def _sha256_file(path: Path, cache: dict[Path, str] | None = None) -> str:
    """Hash a singly-linked ordinary file on disk with optional per-run caching."""
    checked = validate_parent_chain(path)
    if cache is not None and checked in cache:
        return cache[checked]
    if not checked.is_file():
        raise ValueError(f"missing ordinary file: {checked}")
    digest = hashlib.sha256(checked.read_bytes()).hexdigest()
    if cache is not None:
        cache[checked] = digest
    return digest


def _check_no_cjk_in_strings(value: Any, label: str) -> None:
    """Reject any CJK or fullwidth characters inside English metadata/translations."""
    if isinstance(value, str):
        hit = CJK_FULLWIDTH_RE.search(value)
        if hit is not None:
            raise ValueError(
                f"{label}: leaked CJK/fullwidth character {hit.group(0)!r} in {value[:80]!r}"
            )
    elif isinstance(value, dict):
        for key, item in value.items():
            _check_no_cjk_in_strings(item, f"{label}/{key}")
    elif isinstance(value, list):
        for idx, item in enumerate(value):
            _check_no_cjk_in_strings(item, f"{label}[{idx}]")


def _check_ordinary_subtree(subtree_dir: Path, subtree_label: str) -> None:
    """Recursively enforce that every entry in a whitelisted figure subdir is a singly linked ordinary file."""
    for sub_entry in subtree_dir.iterdir():
        sub_info = sub_entry.lstat()
        if stat.S_ISDIR(sub_info.st_mode):
            _check_ordinary_subtree(sub_entry, f"{subtree_label}{sub_entry.name}/")
            continue
        if not stat.S_ISREG(sub_info.st_mode) or sub_info.st_nlink != 1:
            raise ValueError(
                f"{subtree_label}: entry must be a singly linked ordinary file: {sub_entry.name}"
            )


def _check_ordinary_png_directory(
    directory: Path,
    expected_filenames: set[str],
    label: str,
) -> None:
    """Enforce exact ordinary-file membership for a figure directory."""
    checked_dir = validate_parent_chain(directory)
    if not checked_dir.is_dir():
        raise ValueError(f"{label}: missing directory {directory}")
    actual_names: set[str] = set()
    for entry in checked_dir.iterdir():
        info = entry.lstat()
        if entry.name == "svg" and stat.S_ISDIR(info.st_mode):
            for svg_entry in entry.iterdir():
                svg_info = svg_entry.lstat()
                if not stat.S_ISREG(svg_info.st_mode) or svg_info.st_nlink != 1:
                    raise ValueError(
                        f"{label}svg/: entry must be a singly linked ordinary file: {svg_entry.name}"
                    )
            continue
        if entry.name == "papers" and label == "figures/" and stat.S_ISDIR(info.st_mode):
            _check_ordinary_subtree(entry, f"{label}papers/")
            continue
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError(
                f"{label}: entry must be a singly linked ordinary file: {entry.name}"
            )
        actual_names.add(entry.name)
    if actual_names != expected_filenames:
        missing = sorted(expected_filenames - actual_names)
        extra = sorted(actual_names - expected_filenames)
        raise ValueError(
            f"{label}: inventory differs from hardcoded {len(expected_filenames)} baseline "
            f"(actual={len(actual_names)}, missing={missing[:5]}, extra={extra[:5]})"
        )


# ---------------------------------------------------------------------------
# Independent Domain-Invariant Physics & Regression Oracles (54 Key Figures)
# ---------------------------------------------------------------------------


def _oracle_fig00(m: dict[str, Any], _root: Path) -> None:
    ladder = m["modality_ladder_rates_hz"]
    _close(
        ladder,
        {
            "pcm_24k": 24000.0,
            "log_mel": 100.0,
            "ssl": 50.0,
            "neural_codec": 12.5,
            "spoken_text": 4.0,
        },
        "fig00/modality_ladder_rates_hz",
    )
    ordered = [
        ladder["pcm_24k"],
        ladder["log_mel"],
        ladder["ssl"],
        ladder["neural_codec"],
        ladder["spoken_text"],
    ]
    _require(all(a > b for a, b in zip(ordered, ordered[1:])), "fig00: ladder not strictly descending")
    rows = m["rvq_rows"]
    _require(len(rows) == 4, "fig00: expected 4 RVQ rows")
    _close([r["Q"] for r in rows], [1, 2, 3, 4], "fig00/rvq_Q")
    _close([r["bitrate_bps"] for r in rows], [50.0, 100.0, 150.0, 200.0], "fig00/rvq_bitrate")
    snrs = [r["mel_snr_db"] for r in rows]
    _require(all(b > a for a, b in zip(snrs, snrs[1:])), "fig00: RVQ mel_snr_db not strictly rising")
    _close(m["cascaded_v2v_ms"], 1150.0, "fig00/cascaded_v2v_ms")
    _close(m["duplex_v2v_ms"], 320.0, "fig00/duplex_v2v_ms")
    _close(m["v2v_speedup"], m["cascaded_v2v_ms"] / m["duplex_v2v_ms"], "fig00/v2v_speedup")


def _oracle_fig01(m: dict[str, Any], _root: Path) -> None:
    _close(m["f_true_hz"], 6500.0, "fig01/f_true_hz")
    _close(m["f_s_hz"], 8000.0, "fig01/f_s_hz")
    _close(m["f_nyq_hz"], m["f_s_hz"] / 2.0, "fig01/f_nyq_hz")
    _close(m["f_alias_hz"], abs(m["f_true_hz"] - m["f_s_hz"]), "fig01/f_alias_hz")
    _close(m["sample_points_alias_max_diff"], 0.0, "fig01/alias_diff", atol=1e-12)
    bits = m["bits"]
    _close(bits, [4, 6, 8, 10, 12, 14, 16, 20, 24], "fig01/bits")
    expected_sqnr = [20.0 * math.log10(2.0) * b + 10.0 * math.log10(1.5) for b in bits]
    _close(m["sqnr_theoretical_db"], expected_sqnr, "fig01/sqnr_theoretical_db", rtol=1e-6, atol=1e-6)
    max_diff = max(abs(a - b) for a, b in zip(m["sqnr_theoretical_db"], m["sqnr_empirical_db"]))
    _close(m["sqnr_max_abs_diff_db"], max_diff, "fig01/sqnr_max_abs_diff_db", rtol=1e-5, atol=1e-5)


def _oracle_fig02(m: dict[str, Any], _root: Path) -> None:
    _close(
        m["cola_interior_window_sq_sum"]["H_100"],
        {"min": 1.5, "max": 1.5, "mean": 1.5},
        "fig02/H_100_cola",
    )
    _require(m["stft_istft_interior_rms_error"] <= 1e-12, "fig02: STFT-iSTFT RMS error too high")
    _close(m["mel_filterbank_shape"], [40, 257], "fig02/mel_filterbank_shape")
    _close(m["log_mel_shape"], [40, 254], "fig02/log_mel_shape")


def _oracle_fig04(m: dict[str, Any], _root: Path) -> None:
    _close(m["d_head"], 128, "fig04/d_head")
    for base_key in ("base_10000", "base_100000", "base_1000000"):
        _close(m["rope_inner_products"][base_key]["lag_0"], 1.0, f"fig04/{base_key}/lag_0")
    kv = m["kv_cache_gib_b1_32l_bf16"]
    # Exact analytical formula: 32 layers * 2(K,V) * 32 heads * 128 d_head * 2 B * (50*3600) / 2^30
    expected_60m_50_mha32 = (32 * 2 * 32 * 128 * 2 * (50 * 3600)) / (1024**3)
    _close(kv["50hz_mha32"]["60m_gib"], expected_60m_50_mha32, "fig04/50hz_mha32/60m")
    for cfg in kv.values():
        _close(cfg["60m_gib"], 2.0 * cfg["30m_gib"], "fig04/kv_60_vs_30", rtol=1e-6, atol=1e-6)
        _close(cfg["60m_gib"], 6.0 * cfg["10m_gib"], "fig04/kv_60_vs_10", rtol=1e-6, atol=1e-6)
    _close(kv["50hz_mha32"]["60m_gib"], 4.0 * kv["50hz_gqa8"]["60m_gib"], "fig04/mha_vs_gqa", rtol=1e-6)
    _close(kv["50hz_mha32"]["60m_gib"], 16.0 * kv["12p5hz_gqa8"]["60m_gib"], "fig04/50_vs_12p5_gqa", rtol=1e-6)


def _oracle_fig10(m: dict[str, Any], _root: Path) -> None:
    archs = m["architectures"]
    _require(len(archs) == 5, "fig10: expected exactly 5 SSL/codec architectures")
    by_name = {row["name"]: row for row in archs}
    for row in archs:
        _close(
            row["overlap_ratio"],
            row["receptive_field_ms"] / row["stride_ms"],
            f"fig10/{row['name']}/overlap_ratio",
            rtol=1e-6,
            atol=1e-6,
        )
    _close(by_name["EnCodec 24k"]["receptive_field_ms"], 1438.0 / 24.0, "fig10/encodec_rf")
    _close(by_name["HuBERT / WavLM"]["stride_ms"], 20.0, "fig10/hubert_stride")
    _close(by_name["HuBERT / WavLM"]["receptive_field_ms"], 25.0, "fig10/hubert_rf")
    _close(by_name["Whisper Mel+2Conv"]["receptive_field_ms"], 65.0, "fig10/whisper_rf")
    _close(by_name["FastConf. AuT 8\u00d7"]["stride_ms"], 80.0, "fig10/aut_stride")
    _close(by_name["FastConf. AuT 8\u00d7"]["receptive_field_ms"], 165.0, "fig10/aut_rf")
    _close(by_name["Mimi SEANet"]["stride_ms"], 40.0, "fig10/mimi_stride")
    _close(by_name["Mimi SEANet"]["receptive_field_ms"], 4280.0 / 24.0, "fig10/mimi_rf")


def _oracle_fig14(m: dict[str, Any], _root: Path) -> None:
    _close(m["q_levels"], [1, 2, 3, 4, 5, 6, 7, 8], "fig14/q_levels")
    frac = m["residual_energy_fraction"]
    _require(all(a > b > 0.0 for a, b in zip(frac, frac[1:])), "fig14: residual energy must decay")
    expected_snr = [-10.0 * math.log10(e) for e in frac]
    _close(m["cumulative_snr_db"], expected_snr, "fig14/cumulative_snr_db", rtol=1e-5, atol=1e-5)
    expected_delta = [expected_snr[0]] + [
        expected_snr[i] - expected_snr[i - 1] for i in range(1, len(expected_snr))
    ]
    _close(m["marginal_delta_snr_db"], expected_delta, "fig14/marginal_delta_snr_db", rtol=1e-5, atol=1e-5)


def _oracle_fig15(m: dict[str, Any], _root: Path) -> None:
    fu = m["final_util_pct"]
    _close(fu, {"vanilla": 15.625, "ema_reset": 98.4375, "fsq": 100.0}, "fig15/final_util_pct")
    _require(fu["fsq"] > fu["ema_reset"] > fu["vanilla"], "fig15: FSQ must beat EMA-reset and vanilla")


def _oracle_fig16(m: dict[str, Any], _root: Path) -> None:
    """Check complete source rows so that scores from different protocols cannot be spliced."""
    expected = [
        ("Mimi 6-cb", 6, 1.99, 3.43, 0.89, "https://arxiv.org/html/2505.13000v1"),
        ("Mimi 8-cb", 8, 2.26, 3.63, 0.91, "https://aclanthology.org/2026.acl-long.138.pdf#page=6"),
        ("Mimi 16-cb", 16, 2.88, 3.87, 0.94, "https://arxiv.org/html/2601.15621v1"),
        ("Qwen-TTS-12Hz", 16, 3.21, 4.16, 0.96, "https://arxiv.org/html/2601.15621v1"),
    ]
    _require(len(m["configs"]) == len(expected), "fig16: expected four configurations")
    _require(m.get("source_rows") == [r[-1] for r in expected], "fig16/source_rows")
    for row, (name, depth, pesq, utmos, stoi, _) in zip(m["configs"], expected):
        _require(row["name"].startswith(name + " "), f"fig16/name/{name}")
        for key, value in (("pesq_wb", pesq), ("utmos", utmos), ("stoi", stoi),
                           ("token_rate_hz", 12.5 * depth)):
            _close(row[key], value, f"fig16/{name}/{key}")
    _close(m["matched_pesq_gap"], 0.33, "fig16/matched_pesq_gap")


def _oracle_fig18(m: dict[str, Any], _root: Path) -> None:
    _close(m["sample_rate_hz"], 24000, "fig18/sample_rate_hz")
    _close(m["causal_ring_buffer_max_abs_err"], 0.0, "fig18/ring_err", atol=1e-12)
    _require(
        m["ola_boundary_jump_abs"] < m["naive_boundary_jump_abs"] / 10.0,
        "fig18: OLA must reduce boundary jump by >10x",
    )
    expected_extra = [100.0 * p / (100.0 - p) for p in m["ola_overlap_pct"]]
    _close(m["ola_extra_compute_pct"], expected_extra, "fig18/ola_extra_compute_pct", rtol=1e-6, atol=1e-6)


def _oracle_fig20(m: dict[str, Any], _root: Path) -> None:
    _close(m["q_codebooks"], 8, "fig20/q_codebooks")
    _close(m["frame_rate_hz"], 12.5, "fig20/frame_rate_hz")
    base_steps = int(round(60.0 * m["frame_rate_hz"]))
    _close(
        m["steps_at_60s"],
        {
            "parallel": base_steps,
            "delay": base_steps + m["q_codebooks"] - 1,
            "flatten": base_steps * m["q_codebooks"],
        },
        "fig20/steps_at_60s",
    )


def _oracle_fig22(m: dict[str, Any], _root: Path) -> None:
    _close(m["concurrency"], 8, "fig22/concurrency")
    _close(m["deltanet_const_gib"], 0.2109375, "fig22/deltanet_const_gib")
    m30 = m["at_30min_gib"]
    m60 = m["at_60min_gib"]
    _close(
        m30,
        {
            "dual_full": 29.33349609,
            "hybrid_3to1": 7.54431152,
            "moshi_cap": 11.71875,
            "moshi_uncapped": 87.890625,
        },
        "fig22/at_30min_gib",
        rtol=1e-6,
        atol=1e-6,
    )
    _close(
        m60,
        {
            "dual_full": 58.66699219,
            "hybrid_3to1": 14.87768555,
            "moshi_cap": 11.71875,
            "moshi_uncapped": 175.78125,
        },
        "fig22/at_60min_gib",
        rtol=1e-6,
        atol=1e-6,
    )
    # Exact linear attention-KV + constant DeltaNet-state scaling laws
    _close(m60["dual_full"], 2.0 * m30["dual_full"], "fig22/dual_full_2x", rtol=1e-6, atol=1e-6)
    _close(m60["moshi_uncapped"], 2.0 * m30["moshi_uncapped"], "fig22/moshi_uncapped_2x", rtol=1e-6)
    _close(m60["moshi_cap"], m30["moshi_cap"], "fig22/moshi_cap_const")
    const = m["deltanet_const_gib"]
    _close(
        m60["hybrid_3to1"] - const,
        2.0 * (m30["hybrid_3to1"] - const),
        "fig22/hybrid_3to1_linear_plus_const",
        rtol=1e-6,
        atol=1e-6,
    )
    _close(
        m60["hybrid_3to1"] - const,
        0.25 * m60["dual_full"],
        "fig22/hybrid_3to1_quarter_attn_kv",
        rtol=1e-6,
        atol=1e-6,
    )


# Independent transcription of Table 3, https://arxiv.org/html/2510.06961v1.
# The June model card and the December H200 results use different test suites.
_ASR_TABLE_3 = [
    {"model": name, "macro_wer_pct": wer, "rtfx": speed}
    for name, wer, speed in (
        ("Canary-Qwen-2.5B", 5.63, 418.28),
        ("Granite-Speech-3.3-8B", 5.74, 145.42),
        ("Phi 4 Multimodal Instruct", 6.02, 151.1),
        ("Parakeet-TDT v2", 6.05, 3386.02),
        ("Parakeet-TDT v3", 6.32, 3332.74),
        ("Whisper-large-v3", 7.44, 145.51),
    )
]


def _oracle_fig26(m: dict[str, Any], _root: Path) -> None:
    _close(m["rtfx_pareto"], _ASR_TABLE_3, "fig26/rtfx_pareto")
    ranking = [{k: row[k] for k in ("model", "macro_wer_pct")} for row in _ASR_TABLE_3]
    _close(m["open_asr_ranking"], ranking, "fig26/open_asr_ranking")


def _oracle_fig27(m: dict[str, Any], _root: Path) -> None:
    rows = m["x_asr_chunk_eval"]
    _require(len(rows) == 5, "fig27: expected 5 chunk sizes")
    for metric_key in ("ls_clean_wer", "ls_other_wer", "ws_net_cer", "ws_meeting_cer"):
        vals = [r[metric_key] for r in rows]
        _require(all(a > b for a, b in zip(vals, vals[1:])), f"fig27/{metric_key}: not monotonically improving")
    js = m["joiner_steps_at_30s"]
    _close(
        js["tdt_d4_reduction_pct"],
        100.0 * (1.0 - js["tdt_d4"] / js["rnnt"]),
        "fig27/tdt_d4_reduction_pct",
        rtol=1e-5,
        atol=1e-5,
    )


def _oracle_fig31(m: dict[str, Any], _root: Path) -> None:
    _close(m["nfes"], [1, 2, 4, 8, 16, 32], "fig31/nfes")
    for key in ("err_curved_euler", "err_curved_midpoint", "err_ot_cfm_euler", "err_meanflow"):
        curve = m[key]
        _require(len(curve) == 6, f"fig31/{key}: expected 6 points")
        _require(all(a > b > 0.0 for a, b in zip(curve, curve[1:])), f"fig31/{key}: not strictly decreasing")
    for i in range(6):
        _require(
            m["err_curved_midpoint"][i] < m["err_curved_euler"][i],
            f"fig31: midpoint must beat Euler at idx={i}",
        )
    _close(m["err_meanflow"][0], 0.032, "fig31/err_meanflow_nfe1")
    _close(m["err_ot_cfm_euler"][0], 0.42148888, "fig31/err_ot_cfm_nfe1")
    _close(m["err_curved_euler"][0], 5.89553756, "fig31/err_curved_euler_nfe1")
    _require(
        m["err_meanflow"][0] < m["err_ot_cfm_euler"][0] < m["err_curved_euler"][0],
        "fig31: NFE=1 error ordering violated",
    )
    modes = m["modes_latency"]
    _require(len(modes) == 5, "fig31: expected 5 latency modes")
    _close([row["effective_nfe"] for row in modes], [64, 32, 20, 2, 1], "fig31/effective_nfe")
    _close([row["latency_ms"] for row in modes], [434.0, 226.0, 148.0, 31.0, 24.5], "fig31/latency_ms")


def _oracle_fig37(m: dict[str, Any], _root: Path) -> None:
    for key, expected_macro in (
        ("cm_text_only", m["macro_recall_text_pct"]),
        ("cm_prosody_audio", m["macro_recall_audio_pct"]),
    ):
        cm = m[key]
        _require(len(cm) == 4 and all(len(row) == 4 for row in cm), f"fig37/{key}: expected 4x4 matrix")
        for r_idx, row in enumerate(cm):
            _close(sum(row), 1.0, f"fig37/{key}/row{r_idx}_sum", rtol=1e-6, atol=1e-6)
        macro = 100.0 * sum(cm[i][i] for i in range(4)) / 4.0
        _close(expected_macro, macro, f"fig37/{key}/macro_recall")
    _close(m["macro_recall_text_pct"], 56.25, "fig37/macro_recall_text_pct")
    _close(m["macro_recall_audio_pct"], 85.5, "fig37/macro_recall_audio_pct")


def _oracle_fig41(m: dict[str, Any], _root: Path) -> None:
    _close(m["ot_4step_endpoint"], m["x1"], "fig41/ot_4step_endpoint")
    dx = m["curved_4step_euler_endpoint"][0] - m["x1"][0]
    dy = m["curved_4step_euler_endpoint"][1] - m["x1"][1]
    _close(m["curved_4step_drift_l2"], math.hypot(dx, dy), "fig41/curved_4step_drift_l2", rtol=1e-6)
    _close(
        m["repa_speedup_x"],
        m["ksteps_to_fad_2p5_plain"] / m["ksteps_to_fad_2p5_repa"],
        "fig41/repa_speedup_x",
        rtol=1e-6,
    )


def _oracle_fig43(m: dict[str, Any], _root: Path) -> None:
    win = m["itu_bt1359_window_ms"]
    _close(win, [-125.0, 45.0], "fig43/itu_bt1359_window_ms")
    _close(m["xcorr_peak_sync_ms"], 0.0, "fig43/xcorr_peak_sync_ms", atol=1e-9)
    _close(m["xcorr_peak_drift_ms"], -120.0, "fig43/xcorr_peak_drift_ms")
    _require(
        win[0] < m["xcorr_peak_drift_ms"] < m["xcorr_peak_sync_ms"] < win[1],
        "fig43: xcorr sync and drift peaks must lie within ITU-R BT.1359 [-125, +45] ms window",
    )
    _require(
        m["joint_av_in_window_mass_pct"] > 95.0
        and m["joint_av_in_window_mass_pct"] > m["posthoc_v2a_in_window_mass_pct"] + 15.0,
        "fig43: joint AV in-window mass must exceed 95% and beat post-hoc V2A by >15pp",
    )


def _oracle_fig44(m: dict[str, Any], _root: Path) -> None:
    by_method = {row["method"]: row for row in m["separation_methods"]}
    _close(by_method["flowsep"]["saj_overall"], 2.27, "fig44/flowsep/saj_overall")
    _close(by_method["audiosep"]["saj_overall"], 2.67, "fig44/audiosep/saj_overall")
    _close(by_method["sam_audio"]["saj_overall"], 4.52, "fig44/sam_audio/saj_overall")
    _close(by_method["flowsep"]["human_ovr"], 2.42, "fig44/flowsep/human_ovr")
    _close(by_method["audiosep"]["human_ovr"], 2.85, "fig44/audiosep/human_ovr")
    _close(by_method["sam_audio"]["human_ovr"], 4.09, "fig44/sam_audio/human_ovr")
    _require(
        by_method["sam_audio"]["saj_overall"]
        > by_method["audiosep"]["saj_overall"]
        > by_method["flowsep"]["saj_overall"],
        "fig44: empirical SAJ ordering violated",
    )
    _require(
        by_method["sam_audio"]["human_ovr"]
        > by_method["audiosep"]["human_ovr"]
        > by_method["flowsep"]["human_ovr"],
        "fig44: empirical Human OVR ordering violated",
    )
    bok = m["best_of_k"]
    _close(bok["ks"], [1, 2, 4, 8, 16], "fig44/best_of_k/ks")
    _close(
        bok["k8_gain_over_k1_db"],
        bok["mean_db"][3] - bok["mean_db"][0],
        "fig44/k8_gain_over_k1_db",
        rtol=1e-6,
    )


def _oracle_fig47(m: dict[str, Any], _root: Path) -> None:
    _close(m["vad_auc"], 0.5895, "fig47/vad_auc")
    _close(m["prosody_auc"], 0.9807, "fig47/prosody_auc")
    _close(m["semantic_eot_auc"], 0.9918, "fig47/semantic_eot_auc")
    _require(
        0.5 < m["vad_auc"] < m["prosody_auc"] < m["semantic_eot_auc"] <= 1.0,
        "fig47: AUC ordering invariant violated",
    )
    _close(m["vad_400ms_false_cutoff_pct"], 59.5, "fig47/vad_400ms_false_cutoff_pct")
    _close(m["example_tau_end_ms"], 221.08, "fig47/example_tau_end_ms")


def _oracle_fig48(m: dict[str, Any], _root: Path) -> None:
    _close(m["personaplex_smooth_lat_ms"], 70.0, "fig48/personaplex_smooth_lat_ms")
    _close(m["personaplex_smooth_tor"], 0.992, "fig48/personaplex_smooth_tor")
    _close(m["voice_sim_600s_pinned"], 0.929, "fig48/voice_sim_600s_pinned")
    _close(m["voice_sim_600s_fifo"], 0.53, "fig48/voice_sim_600s_fifo")
    if "fifo_eviction_cliff" in m:
        _require("139.84 s" in str(m["fifo_eviction_cliff"]), "fig48: fifo_eviction_cliff must state 139.84 s")
    _require(
        m["voice_sim_600s_pinned"] - m["voice_sim_600s_fifo"] > 0.35,
        "fig48: pinned KV must outperform FIFO voice similarity by >0.35",
    )


def _oracle_fig50(m: dict[str, Any], _root: Path) -> None:
    _require(
        m["cascade_p50_ms"] < m["cascade_p95_ms"] < m["cascade_p99_ms"],
        "fig50: cascade percentiles not strictly increasing",
    )
    _require(
        m["native_s2s_p50_ms"] < m["native_s2s_p99_ms"],
        "fig50: native S2S p50 must be below p99",
    )
    _require(
        m["native_s2s_p50_ms"] < m["opt_cascade_p50_ms"] < m["cascade_p50_ms"],
        "fig50: native S2S must beat optimized and baseline cascade p50",
    )


def _oracle_fig52(m: dict[str, Any], _root: Path) -> None:
    _require(len(m["gemini_uncompressed"]) == 3, "fig52: missing uncompressed anchors")
    for k, actual in zip((1, 10, 40), m["gemini_uncompressed"]):
        _close(actual, .01392 + .00315 * (k-1), f"fig52/uncompressed/{k}")
    _close(m["gemini_tight_10"], .02904, "fig52/tight")
    _close(m["gemini_wide_40"], .0930375, "fig52/wide")
    _close(m["gemini_comp_10turn_usd_min"], 0.0423, "fig52/gemini_usd_min")
    _close(m["oai_10turn_cached_usd_min"], 0.0431, "fig52/oai_cached_usd_min")
    _close(m["oai_10turn_busted_usd_min"], 0.152, "fig52/oai_busted_usd_min")
    # Figure 52 uses a token bill. E12-13 separately assumes a fixed backend charge.
    # Use cents per million to preserve the exact rounding tie at USD 0.06995/min.
    cached = Decimal("0.05") + Decimal(4700 * 250 + 28800 * 25 + 1600 * 1000) / 500_000_000
    uncached = Decimal("0.05") + Decimal(33500 * 250 + 1600 * 1000) / 500_000_000
    _require(
        m.get("gpt_live_11_two_tier_note") == (
            f"frontend $0.0500/min + backend LLM -> cached ${cached:.4f}/min, "
            f"uncached ${uncached:.4f}/min"
        ),
        "fig52: gpt-live-1.1 two-tier billing note malformed",
    )
    _require(
        m["gemini_comp_10turn_usd_min"]
        < m["oai_10turn_cached_usd_min"]
        < m["oai_10turn_busted_usd_min"],
        "fig52: billing tier ordering violated",
    )
    split = m["snapshot_reference"]["active_split_pct"]
    _close(sum(split.values()), 100, "fig52/active_split_pct_sum")


def _oracle_fig56(m: dict[str, Any], _root: Path) -> None:
    # Wave-6B E10-12 live audio_reward_hacking_sim regression guard (replaces old synthetic 4.46% / 3.16)
    _require(
        not math.isclose(m["guarded_final_wer_pct"], 4.46, abs_tol=1e-3),
        "fig56: stale synthetic 4.46% guarded_final_wer_pct regression detected (expected E10-12 4.36%)",
    )
    _close(m["guarded_final_wer_pct"], 4.36, "fig56/guarded_final_wer_pct")
    _close(m["collapse_p95_G8_pct"], 66.34, "fig56/collapse_p95_G8_pct")
    _close(m["guarded_final_mos"], 4.408, "fig56/guarded_final_mos")
    _close(m["hacked_final_mos"], 3.267, "fig56/hacked_final_mos")
    _require(
        m["guarded_final_mos"] - m["hacked_final_mos"] > 1.1,
        "fig56: guarded MOS must exceed reward-hacked MOS by >1.1",
    )


def _oracle_fig58(m: dict[str, Any], _root: Path) -> None:
    _require(
        m["duplexpo_tor_pct"] > m["global_rl_tor_pct"] > m["base_tor_pct"],
        "fig58: DuplexPO TOR ordering violated",
    )
    _require(
        m["duplexpo_reasoning_pct"] > m["global_rl_reasoning_pct"],
        "fig58: DuplexPO must outperform global RL on reasoning retention",
    )


def _oracle_fig60(m: dict[str, Any], _root: Path) -> None:
    _close(
        m["p99_speedup_vs_sglang"],
        round(m["voxserve_99slo_qps"] / m["sglang_99slo_qps"], 2),
        "fig60/p99_speedup_vs_sglang",
    )


def _oracle_fig62(m: dict[str, Any], _root: Path) -> None:
    _close(m["nfe_grid"], [1, 2, 4, 8, 16, 32], "fig62/nfe_grid")
    for nfe, rtf, rtfx in zip(m["nfe_grid"], m["rtf_grid"], m["rtfx_grid"]):
        _close(rtf, 0.04 * nfe, f"fig62/rtf_nfe{nfe}", rtol=1e-6, atol=1e-6)
        _close(rtf * rtfx, 1.0, f"fig62/rtf_x_rtfx_nfe{nfe}", rtol=1e-2, atol=1e-2)


def _oracle_fig65(m: dict[str, Any], _root: Path) -> None:
    # Hand-counted alignments. Changing numerator and denominator together must fail too.
    pairs = {
        "equiv": {"unsafe_regex": [2, 5], "cer": [3, 33], "mer": [0, 16]},
        "one_word": {"unsafe_regex": [1, 3], "cer": [6, 12], "mer": [1, 6]},
    }
    _require(m["edit_counts"] == pairs, "fig65/edit_counts differ from text alignments")
    for case, key in (("equiv", "e13_03_cs_equiv_pct"), ("one_word", "e13_03_cs_1word_pct")):
        for metric, (errors, total) in pairs[case].items():
            _close(m[key][metric], round(100 * errors / total, 2), f"fig65/{case}/{metric}")


def _manifest_edition_cutoff_date(root: Path) -> str:
    manifest_candidate = root / BOOK_MANIFEST_REL
    if manifest_candidate.is_file():
        manifest_obj = strict_json_loads(validate_parent_chain(manifest_candidate).read_bytes())
        return edition_cutoff_date(manifest_obj)
    return edition_cutoff_date({})


def _oracle_fig67(m: dict[str, Any], root: Path) -> None:
    expected_cutoff = _manifest_edition_cutoff_date(root)
    # Independent cross-check against live snapshot file and book_manifest.json SSOT
    snap_path = validate_parent_chain(root / SNAPSHOT_2026_12_REL)
    snap = strict_json_loads(snap_path.read_bytes())
    _close(snap["snapshot_date"], expected_cutoff, "fig67/manifest_vs_snapshot_date")
    _close(m["snapshot_date"], expected_cutoff, "fig67/snapshot_date")
    _close(m["asr_count"], 6, "fig67/asr_count")
    _close(m["understanding_count"], 11, "fig67/understanding_count")
    _close(m["tts_count"], 10, "fig67/tts_count")
    _close(m["codec_count"], 11, "fig67/codec_count")
    _close(snap["snapshot_date"], m["snapshot_date"], "fig67/live_snapshot_date")
    matrices = snap["sota_matrices"]
    m1 = matrices["matrix_1_open_asr_leaderboard"]
    legacy = m1["entries"]
    qwen_legacy = [row for row in legacy if row["model"] == "Qwen3-ASR-1.7B"]
    if "hf_2026_06_26_7set_no_tedlium" in m1:
        _require(
            len(qwen_legacy) == 0,
            "fig67: June 7-set Qwen3-ASR-1.7B must stay isolated from legacy_8set entries",
        )
        june_entries = m1["hf_2026_06_26_7set_no_tedlium"].get("entries", [])
        qwen_june = [row for row in june_entries if row["model"] == "Qwen3-ASR-1.7B"]
        _require(
            len(qwen_june) == 1
            and qwen_june[0].get("suite") == "hf_2026_06_26_7set_no_tedlium"
            and qwen_june[0].get("rtfx") is None,
            "fig67: missing June 7-set speed cannot be replaced with a different suite",
        )
    else:
        _require(
            len(qwen_legacy) == 1
            and qwen_legacy[0]["suite"] == "legacy_8set"
            and qwen_legacy[0]["rtfx"] is None,
            "fig67: missing eight-set speed cannot be replaced with a different suite",
        )
    _close(m["asr_pairs"], _ASR_TABLE_3, "fig67/asr_pairs")
    _close(len(m["asr_pairs"]), m["asr_count"], "fig67/measured_pairs")
    _require(
        0 < m["asr_count"] <= len(matrices["matrix_1_open_asr_leaderboard"]["entries"]),
        "fig67: asr_count exceeds live snapshot entries",
    )
    _require(
        0 < m["understanding_count"] <= len(matrices["matrix_4_audio_understanding_and_reasoning"]["entries"]),
        "fig67: understanding_count exceeds live snapshot entries",
    )
    _require(
        0 < m["tts_count"] <= len(matrices["matrix_2_seed_tts_and_emergent_tts"]["seed_tts_eval"]),
        "fig67: tts_count exceeds live snapshot entries",
    )
    _require(
        0 < m["codec_count"] <= len(matrices["matrix_3_neural_codec_reconstruction"]["signal_and_perceptual_table"]),
        "fig67: codec_count exceeds live snapshot entries",
    )


def _oracle_fig68(m: dict[str, Any], root: Path) -> None:
    lock_path = validate_parent_chain(root / LOCKFILE_REL)
    lock = strict_json_loads(lock_path.read_bytes())
    repos = lock["repositories"]
    tier_counts = Counter(r["license_tier"] for r in repos)
    expected_total = len(repos)
    expected_clean = int(tier_counts.get("permissive", 0))
    expected_warn = int(tier_counts.get("weak_copyleft", 0))
    expected_blocked = int(
        tier_counts.get("non_commercial_research", 0)
        + tier_counts.get("strong_copyleft", 0)
        + tier_counts.get("closed_api_metadata_only", 0)
    )
    min_pinned = 268
    manifest_candidate = root / BOOK_MANIFEST_REL
    if manifest_candidate.is_file():
        manifest_obj = strict_json_loads(validate_parent_chain(manifest_candidate).read_bytes())
        floors = manifest_obj.get("quality_floors")
        if isinstance(floors, dict) and isinstance(floors.get("min_lockfile_pinned"), int):
            min_pinned = int(floors["min_lockfile_pinned"])
    _require(
        expected_total >= min_pinned,
        f"fig68: live lockfile has only {expected_total} repos (<{min_pinned})",
    )
    _close(m["total_repos_audited"], expected_total, "fig68/total_repos_audited")
    _close(m["clean_pass_repos"], expected_clean, "fig68/clean_pass_repos")
    _close(m["conditional_warn_repos"], expected_warn, "fig68/conditional_warn_repos")
    _close(m["blocked_repos"], expected_blocked, "fig68/blocked_repos")
    for tier in ("non_commercial_research", "strong_copyleft", "closed_api_metadata_only"):
        _close(m[tier], tier_counts[tier], f"fig68/{tier}")
    _close(m["default_fetch"], sum(r["fetch_enabled"] is True for r in repos), "fig68/default_fetch")
    _close(
        m["clean_pass_repos"] + m["conditional_warn_repos"] + m["blocked_repos"],
        m["total_repos_audited"],
        "fig68/repo_partition_sum",
    )


def _oracle_fig70(m: dict[str, Any], _root: Path) -> None:
    _close(m["mono_fisher_info"], 0.0, "fig70/mono_fisher_info", atol=1e-12)
    pts = m["psi_empirical_pts"]
    ordered = [pts["0deg"], pts["20deg"], pts["45deg"], pts["60deg"], pts["90deg"]]
    _require(all(a < b for a, b in zip(ordered, ordered[1:])), "fig70: psi curve not strictly rising")
    _close(pts["90deg"], m["psi_theory_90deg"], "fig70/psi_90deg_vs_theory", rtol=1e-2, atol=5e-3)


def _oracle_fig72(m: dict[str, Any], _root: Path) -> None:
    _close(m["sigma_min_exact"], 0.1414, "fig72/sigma_min_exact")
    _require(
        m["rms_120_sigma035"] < m["rms_120_no_noise"] / 100.0,
        "fig72: sigma-VAE noise floor must suppress drift RMS by >100x",
    )


def _oracle_fig74(m: dict[str, Any], root: Path) -> None:
    # Independent latency budget: fixed overhead plus the number of attention pairs.
    ratio = 32 * (4 + 0.0004 * 160**2) / (4 * (4 + 0.0004 * 16 * 48))
    _close(m["block_vs_full_ttfa_10s_x"], round(ratio, 2), "fig74/block_vs_full_ttfa_10s_x")
    for lang in ("chapters", "chapters_en"):
        path = root / lang / "17_continuous-and-diffusion-audio-lm.md"
        if path.is_file():
            _require(f"{ratio:.2f}" in path.read_text(encoding="utf-8"),
                     f"fig74: stale first-packet example in {lang}")


def _oracle_fig75(m: dict[str, Any], _root: Path) -> None:
    jb = m["voicejailbreak_base_to_narrative_pct"]
    amb = m["ambient_raw_vs_cadv_pct"]
    pgd = m["pgd_eps024_undefended_vs_defended_pct"]
    _require(jb[1] > jb[0] + 50.0, "fig75: narrative jailbreak amplification invariant violated")
    _require(amb[1] < amb[0] - 50.0, "fig75: cADV ambient defense reduction invariant violated")
    _require(pgd[1] < pgd[0] - 50.0, "fig75: adversarial PGD defense reduction invariant violated")
    _require(
        m["pgd_broad_eps024_pct"] >= pgd[0],
        "fig75: wideband undefended PGD ASR must be >= masked PGD ASR",
    )


def _oracle_fig77(m: dict[str, Any], _root: Path) -> None:
    _require(
        m["latent_codec_ber_pct"] < m["waveform_codec_ber_pct"] / 10.0,
        "fig77: latent watermark BER must beat waveform BER by >10x",
    )
    _require(
        m["redwing_z_at_2steps"] > 5.0 * m["hash_z_at_2steps"],
        "fig77: RedWing z-score must exceed hash baseline by >5x",
    )
    _require(
        m["latent_post_rvq_cap_bps"] > 20.0 * m["wave_post_rvq_cap_bps"],
        "fig77: latent post-RVQ capacity must exceed waveform capacity by >20x",
    )


def _oracle_fig78(m: dict[str, Any], _root: Path) -> None:
    _close(m["itu_window_ms"], [-125, 45], "fig78/itu_window_ms")
    _close(m["ebu_r37_window_ms"], [-60, 40], "fig78/ebu_r37_window_ms")
    _close(m["lag_trap_offset_ms"], -120.0, "fig78/lag_trap_offset_ms")
    _require(m["lag_trap_lse_d"] < m["random_lse_d"], "fig78: lag trap LSE-D must be below random")
    _require(m["lag_trap_lse_c"] > m["random_lse_c"], "fig78: lag trap LSE-C must exceed random")


def _oracle_fig80(m: dict[str, Any], _root: Path) -> None:
    _require(
        m["toneunit_tone_acc_pct"] > m["semantic_only_tone_acc_pct"] + 50.0,
        "fig80: ToneUnit accuracy must exceed semantic-only by >50pp",
    )
    _require(
        m["residual_vq_tone_acc_pct"] > m["semantic_only_tone_acc_pct"] + 50.0,
        "fig80: Residual VQ accuracy must exceed semantic-only by >50pp",
    )
    _require(
        m["toneunit_rmse_cents"] < m["semantic_only_rmse_cents"] / 2.0,
        "fig80: ToneUnit F0 RMSE must be <1/2 of semantic-only",
    )
    _require(
        m["residual_vq_rmse_cents"] < m["semantic_only_rmse_cents"] / 5.0,
        "fig80: Residual VQ F0 RMSE must be <1/5 of semantic-only",
    )
    lal = m["lal_margin_before_after"]
    _require(lal[0] < 0.0 < lal[1], "fig80: LAL must flip acoustic LID margin from negative to positive")


def _oracle_fig80b(m: dict[str, Any], _root: Path) -> None:
    ratios = m["audio_to_text_ratio_12p5hz"]
    _require(
        ratios["english_mono"] > ratios["zh_en_codeswitch"] > ratios["low_resource_yoruba"] > 0.0,
        "fig80b: audio-to-text token ratio must drop from EN mono -> ZH-EN code-switch -> Yoruba",
    )
    _close(
        m["yoruba_bpe_fertility_vs_en"],
        ratios["english_mono"] / ratios["low_resource_yoruba"],
        "fig80b/yoruba_bpe_fertility_vs_en",
        rtol=1e-3,
        atol=1e-3,
    )
    _close(m["lal_margin_before"], -1.2, "fig80b/lal_margin_before")
    _close(m["lal_margin_after"], 1.595, "fig80b/lal_margin_after")
    _require(
        m["lal_margin_before"] < 0.0 < m["lal_margin_after"],
        "fig80b: LAL must flip acoustic LID margin from negative to positive",
    )
    _close(
        m["lal_margin_gain"],
        m["lal_margin_after"] - m["lal_margin_before"],
        "fig80b/lal_margin_gain",
        rtol=1e-6,
        atol=1e-6,
    )


def _oracle_fig81(m: dict[str, Any], _root: Path) -> None:
    for timeout, count in ((600, 150), (1500, 20)):
        z = (math.log(timeout) - 6.75) / 0.45
        _close(m[f"stutter_{timeout}ms_theory_pct"], round(50.0 * math.erfc(z / math.sqrt(2.0)), 4),
               f"fig81/theory_{timeout}")
        _close(m[f"stutter_{timeout}ms_cutoff_pct"], count / 2.0, f"fig81/sample_{timeout}")
    _close(m["stutter_adaptive_cutoff_pct"], 4.5, "fig81/adaptive_cutoff")
    _close(m["stutter_adaptive_mean_ms"], 1989.18, "fig81/adaptive_mean")
    _close(m["stutter_rescued_pct"], 94.0, "fig81/rescued")
    keys = ("random", "device_leak", "balanced", "inverted")
    _close(m["naive_auc"], dict(zip(keys, (0.8646, 0.9850, 0.4786, 0.1067))), "fig81/naive")
    _close(m["deconf_auc"], dict(zip(keys, (0.5343, 0.5763, 0.5879, 0.5559))), "fig81/deconf")


def _oracle_fig82(m: dict[str, Any], _root: Path) -> None:
    _close(m["ecog_chunk_step_ms"], 80.0, "fig82/ecog_chunk_step_ms")
    _close(m["ecog_streaming_ms"], 210.0, "fig82/ecog_streaming_ms")
    _close(m["ecog_batch_ms"], 3630.0, "fig82/ecog_batch_ms")
    _close(m["dcase_source_pauc"], 1.0, "fig82/dcase_source_pauc")
    _close(m["dcase_shift_pauc"], 0.6957, "fig82/dcase_shift_pauc")
    _close(m["dcase_adapted_pauc"], 0.9997, "fig82/dcase_adapted_pauc")
    _close(m["dcase_single_mic_noise_pauc"], 0.5432, "fig82/dcase_single_mic_noise_pauc")
    _close(m["dcase_dual_mic_pauc"], 0.9937, "fig82/dcase_dual_mic_pauc")
    _require(
        m["dcase_source_pauc"] - m["dcase_shift_pauc"] > 0.30,
        "fig82: domain shift must cause >0.30 pAUC drop",
    )
    _require(
        m["dcase_adapted_pauc"] > 0.99 and m["dcase_dual_mic_pauc"] > 0.99,
        "fig82: adapted and dual-mic pAUC must recover above 0.99",
    )


def _oracle_fig82b(m: dict[str, Any], _root: Path) -> None:
    _close(m["dcase_source_pauc"], 1.0, "fig82b/dcase_source_pauc")
    _close(m["dcase_shift_pauc"], 0.6957, "fig82b/dcase_shift_pauc")
    _close(m["dcase_adapted_pauc"], 0.9997, "fig82b/dcase_adapted_pauc")
    _close(
        m["dcase_shift_drop"],
        m["dcase_source_pauc"] - m["dcase_shift_pauc"],
        "fig82b/dcase_shift_drop",
        rtol=1e-5,
        atol=1e-5,
    )
    _close(
        m["dcase_adapt_recovery"],
        m["dcase_adapted_pauc"] - m["dcase_shift_pauc"],
        "fig82b/dcase_adapt_recovery",
        rtol=1e-5,
        atol=1e-5,
    )
    _close(m["dcase_single_mic_noise_pauc"], 0.5432, "fig82b/dcase_single_mic_noise_pauc")
    _close(m["dcase_dual_mic_pauc"], 0.9937, "fig82b/dcase_dual_mic_pauc")
    _close(
        m["dcase_dual_mic_gain"],
        m["dcase_dual_mic_pauc"] - m["dcase_single_mic_noise_pauc"],
        "fig82b/dcase_dual_mic_gain",
        rtol=1e-5,
        atol=1e-5,
    )
    _require(
        m["dcase_shift_drop"] > 0.30
        and m["dcase_adapted_pauc"] > 0.99
        and m["dcase_dual_mic_pauc"] > 0.99,
        "fig82b: DCASE shift drop >0.30 and adapted/dual-mic >0.99 recovery invariants violated",
    )


def _oracle_fig83(m: dict[str, Any], _root: Path) -> None:
    _close(m["n_traps"], 15, "fig83/n_traps")
    # Independent analytical dead-code fraction for 4D FSQ with 3/4 active per axis: 1 - (3/4)^4
    _close(
        m["fsq_4d_dead_code_pct"],
        100.0 * (1.0 - (3.0 / 4.0) ** 4),
        "fig83/fsq_4d_dead_code_pct",
        rtol=1e-4,
        atol=1e-3,
    )
    _close(m["rtf_safe_10s_backlog_ms"], 0.0, "fig83/rtf_safe_10s_backlog_ms")
    _close(m["rtf_safe_slack_ms"], 15.2, "fig83/rtf_safe_slack_ms")
    _close(m["rtf_10s_backlog_ms"], 2500.0, "fig83/rtf_10s_backlog_ms")
    _close(m["wer_norm_swing_pp"], 100.0, "fig83/wer_norm_swing_pp")


def _oracle_fig85(m: dict[str, Any], _root: Path) -> None:
    _require(
        m["gspo_seq_ratio_var"] < m["token_ratio_var"] / 100.0,
        "fig85: GSPO sequence variance must reduce token ratio variance by >100x",
    )
    _close(
        m["token_ratio_var"] / m["gspo_seq_ratio_var"],
        m["gspo_var_reduction_x"],
        "fig85/gspo_var_reduction_x",
        rtol=1e-2,
        atol=0.5,
    )
    _require(m["kl_exact"] > 0.0, "fig85: exact KL divergence must be strictly positive")
    _require(
        m["kl_k3_var"] < m["kl_k1_var"],
        "fig85: Schulman k3 variance must be strictly below k1 variance",
    )
    _require(
        m["kl_k3_min_val"] >= 0.0,
        "fig85: Schulman k3 estimator must remain pointwise non-negative",
    )
    _close(
        m["kl_k1_var"] / m["kl_k3_var"],
        m["kl_k3_var_reduction_x"],
        "fig85/kl_k3_var_reduction_x",
        rtol=1e-2,
        atol=0.1,
    )
    _require(
        m["kl_k3_var_reduction_x"] > 50.0,
        "fig85: Schulman k3 variance reduction must exceed 50x",
    )


def _oracle_fig86(m: dict[str, Any], _root: Path) -> None:
    # Pollaczek-Khinchine exact 2x factor between M/M/1 and M/D/1 waiting times
    _close(m["mm1_wq_rho08_ms"], 2.0 * m["md1_wq_rho08_ms"], "fig86/mm1_vs_md1")
    _close(m["mm1_wq_rho08_ms"], 80.0, "fig86/mm1_wq_rho08_ms")
    _close(m["heavy_traffic_blowup_x"], 19.0, "fig86/heavy_traffic_blowup_x")
    # Exponential survival at 1 mean dwell time: exp(-1) = 0.367879...
    _close(m["ctmc_surv_250ms"], math.exp(-1.0), "fig86/ctmc_surv_exp_minus_1", rtol=1e-3, atol=1e-4)


def _oracle_fig87(m: dict[str, Any], _root: Path) -> None:
    # Independent per-sample error powers at seed 2026, from 2 to 8 bits.
    _close(m["sqnr_gauss_2to8_db"], [2.501808, 9.528903, 16.130898, 22.467140, 28.621377, 34.687058, 40.775017],
           "fig87/gaussian_sweep")
    _close(m["sqnr_heavy_2to8_db"], [1.608921, 2.691929, 4.899420, 10.645797, 16.819444, 22.901711, 28.958028],
           "fig87/heavy_sweep")
    _close(m["sqnr_drop_2to8_db"], [0.892887, 6.836975, 11.231478, 11.821343, 11.801932, 11.785347, 11.816990],
           "fig87/drop_sweep")
    bits = m["kkt_optimal_bits"]
    _close(bits, [5.8856, 7.8856, 11.8856], "fig87/kkt_optimal_bits")
    # Independent KKT equal-sensitivity bit-spacing invariant: delta_b = 0.5 * log2(H_i / H_j)
    _close(bits[1] - bits[0], 2.0, "fig87/kkt_spacing_1_0", rtol=1e-6, atol=1e-6)
    _close(bits[2] - bits[1], 4.0, "fig87/kkt_spacing_2_1", rtol=1e-6, atol=1e-6)
    _close(m["kkt_loss_reduction_x"], 20.42, "fig87/kkt_loss_reduction_x")
    _close(m["kurtosis_gauss"], 2.98, "fig87/kurtosis_gauss")
    _close(m["kurtosis_heavy"], 34.14, "fig87/kurtosis_heavy")
    _require(m["kurtosis_heavy"] > 10.0 * m["kurtosis_gauss"], "fig87: heavy-tail kurtosis must exceed 10x Gaussian")
    try:
        from codes.chapters.appendix_c.verify_gate3 import (
            sample_heavy_tail_activations,
            sym_quant_sqnr_db,
        )

        ht = sample_heavy_tail_activations(
            n_samples=50000, outlier_prob=0.02, outlier_scale=7.0, seed=2026
        )
        _require(
            sym_quant_sqnr_db(ht["x_gauss"], 2) > sym_quant_sqnr_db(ht["x_heavy"], 2),
            "fig87: full 2^B-level 2-bit Gaussian SQNR must strictly exceed heavy-tail SQNR",
        )
        _close(m["sqnr_4bit_gauss_db"], round(float(ht["sqnr_4bit_gauss_db"]), 2), "fig87/sqnr_4bit_gauss_db")
        _close(m["sqnr_4bit_heavy_db"], round(float(ht["sqnr_4bit_heavy_db"]), 2), "fig87/sqnr_4bit_heavy_db")
        _close(m["sqnr_4bit_drop_db"], round(float(ht["sqnr_4bit_drop_db"]), 2), "fig87/sqnr_4bit_drop_db")
    except ImportError:
        _require(14.5 <= m["sqnr_4bit_gauss_db"] <= 17.5, "fig87/sqnr_4bit_gauss_db range")
        _require(3.5 <= m["sqnr_4bit_heavy_db"] <= 6.5, "fig87/sqnr_4bit_heavy_db range")
        _require(m["sqnr_4bit_drop_db"] > 9.0, "fig87/sqnr_4bit_drop_db > 9 dB")
    _close(
        m["sqnr_4bit_gauss_db"] - m["sqnr_4bit_heavy_db"],
        m["sqnr_4bit_drop_db"],
        "fig87/sqnr_drop_diff",
        rtol=1e-4,
        atol=1e-2,
    )


def _oracle_fig155(m: dict[str, Any], _root: Path) -> None:
    _close(m["alpha"], 0.34, "fig155/alpha")
    _close(m["beta"], 0.28, "fig155/beta")
    kv = m["kappa_values"]
    _close(kv["text"], 1.0, "fig155/kappa_text")
    _close(kv["semantic_12p5hz"], 12.5 * 11.0 / 30.0, "fig155/kappa_sem", rtol=1e-3, atol=1e-3)
    _close(kv["mimi_8cb_12p5hz"], 8.0 * kv["semantic_12p5hz"], "fig155/kappa_mimi", rtol=1e-3, atol=1e-3)
    _close(kv["rvq_8cb_50hz"], 50.0 * 8.0 * 10.0 / 30.0, "fig155/kappa_rvq50", rtol=1e-3, atol=1e-3)
    keys = ("kappa_1p00", "kappa_4p58", "kappa_36p67", "kappa_133p33")
    losses = [m["loss_at_1e21_flops"][k] for k in keys]
    n_opts = [m["n_opt_b_at_1e21_flops"][k] for k in keys]
    d_opts = [m["d_opt_b_at_1e21_flops"][k] for k in keys]
    _require(all(a < b for a, b in zip(losses, losses[1:])), "fig155: optimal loss must increase monotonically with kappa")
    _require(all(a > b > 0.0 for a, b in zip(n_opts, n_opts[1:])), "fig155: optimal N* must shrink monotonically with kappa")
    _require(all(a < b for a, b in zip(d_opts, d_opts[1:])), "fig155: optimal D* must expand monotonically with kappa")
    exp_shift = m["beta"] / (m["alpha"] + m["beta"])
    _close(
        m["rvq50_n_shrink_factor"],
        kv["rvq_8cb_50hz"] ** (-exp_shift),
        "fig155/rvq50_n_shrink_factor",
        rtol=1e-3,
        atol=1e-3,
    )
    _close(
        m["rvq50_dn_ratio_mult"],
        kv["rvq_8cb_50hz"] ** (2.0 * exp_shift),
        "fig155/rvq50_dn_ratio_mult",
        rtol=1e-3,
        atol=0.05,
    )


def _oracle_fig156(m: dict[str, Any], _root: Path) -> None:
    _close(m["lsh_b16_r8_s_star"], (1.0 / 16.0) ** (1.0 / 8.0), "fig156/lsh_b16_r8_s_star", rtol=1e-3, atol=1e-3)
    _close(m["lsh_b32_r4_s_star"], (1.0 / 32.0) ** (1.0 / 4.0), "fig156/lsh_b32_r4_s_star", rtol=1e-3, atol=1e-3)
    _close(m["lsh_b8_r16_s_star"], (1.0 / 8.0) ** (1.0 / 16.0), "fig156/lsh_b8_r16_s_star", rtol=1e-3, atol=1e-3)
    _close(
        m["lsh_b16_r8_p_hit_at_s_star_pct"],
        100.0 * (1.0 - (15.0 / 16.0) ** 16),
        "fig156/lsh_b16_r8_p_hit_at_s_star_pct",
        rtol=1e-3,
        atol=0.05,
    )
    _require(m["lsh_b16_r8_p_hit_at_s_star_pct"] > 60.0, "fig156: LSH P_hit(s*) must exceed 60%")
    alpha_dec = 0.85 * (1.0 - 1.0 / 100.0)
    _close(
        m["collapse_gen8_var_pct_pure_synth"],
        100.0 * (alpha_dec ** 8),
        "fig156/collapse_gen8_var_pct_pure_synth",
        rtol=1e-3,
        atol=0.05,
    )
    _close(
        m["collapse_gen8_std_pct_pure_synth"],
        10.0 * math.sqrt(m["collapse_gen8_var_pct_pure_synth"]),
        "fig156/collapse_gen8_std_pct_pure_synth",
        rtol=1e-3,
        atol=0.05,
    )
    _require(
        m["collapse_gen8_var_pct_pure_synth"]
        < m["collapse_gen8_var_pct_anchor20"]
        < m["collapse_fixed_point_anchor50_pct"],
        "fig156: real-data anchor variance retention ordering violated",
    )
    _require(
        m["tail_2sigma_retention_gen8_pure_synth_pct"] < 1.0,
        "fig156: pure-synthetic >2sigma prosody tail retention at gen 8 must collapse below 1%",
    )


def _oracle_fig157(m: dict[str, Any], _root: Path) -> None:
    _close(m["sign_flip_length_ratio"], 1.35 / 1.10, "fig157/sign_flip_length_ratio", rtol=1e-3, atol=1e-3)
    _close(m["raw_margin_ratio2_scaled"], -6.8, "fig157/raw_margin_ratio2_scaled")
    _close(m["dpo_margin_ratio2_e10_08"], -1.84, "fig157/dpo_margin_ratio2_e10_08")
    _close(m["simpo_margin_invariant"], 0.2, "fig157/simpo_margin_invariant")
    _require(
        m["raw_margin_ratio2_scaled"] < m["dpo_margin_ratio2_e10_08"] < 0.0 < m["simpo_margin_invariant"],
        "fig157: DPO negative duration-bias flip vs SimPO positive invariant violated",
    )
    _close(
        m["kto_hand_pos_loss"],
        1.0 - 1.0 / (1.0 + math.exp(-0.20 * (1.0 - 0.25))),
        "fig157/kto_hand_pos_loss",
        rtol=1e-3,
        atol=1e-3,
    )
    _close(
        m["kto_hand_neg_loss"],
        1.33 * (1.0 - 1.0 / (1.0 + math.exp(-0.20 * (0.25 - (-1.0))))),
        "fig157/kto_hand_neg_loss",
        rtol=1e-3,
        atol=1e-3,
    )
    _require(
        m["kto_hand_neg_loss"] > m["kto_hand_pos_loss"] > 0.0,
        "fig157: KTO loss-aversion must make negative loss strictly exceed positive loss",
    )


def _oracle_fig158(m: dict[str, Any], _root: Path) -> None:
    _close(m["grpo_weight_at_rho1p3"], 0.0, "fig158/grpo_weight_at_rho1p3", atol=1e-12)
    _close(m["dapo_upper_clip"], 1.28, "fig158/dapo_upper_clip")
    _require(m["dapo_upper_clip"] > 1.20, "fig158: DAPO clip-higher must exceed vanilla GRPO 1.20")
    _close(m["sapo_weight_at_rho1p0"], 1.0, "fig158/sapo_weight_at_rho1p0", rtol=1e-3, atol=1e-3)
    _require(
        0.0 < m["sapo_weight_at_rho1p5"] < m["sapo_weight_at_rho1p0"],
        "fig158: SAPO gate must decay smoothly while remaining strictly positive at rho=1.5",
    )
    _close(m["cispo_weight_at_rho1p5"], m["dapo_upper_clip"], "fig158/cispo_weight_at_rho1p5")
    _close(m["grpo_penalty_dilution_40_to_400_x"], 400.0 / 40.0, "fig158/grpo_penalty_dilution_40_to_400_x")
    _close(m["dr_grpo_fixed_lmax"], 200, "fig158/dr_grpo_fixed_lmax")


def _oracle_fig159(m: dict[str, Any], _root: Path) -> None:
    _require(
        m["single_threshold_fragments"] > m["schmitt_fragments"] == 1,
        "fig159: Schmitt+hangover must keep 1 contiguous segment vs single-threshold fragmentation",
    )
    _close(m["hangover_tail_frames"], 3, "fig159/hangover_tail_frames")
    _close(m["sla_max_hang_at_350ms"], m["sla_budget_ms"] - m["t_pipe_ref_ms"], "fig159/sla_max_hang_at_350ms")
    _require(
        m["pause_protect_min_ms"] > m["sla_max_hang_at_350ms"],
        "fig159: empty feasible region requires pause_protect_min_ms (400) > sla_max_hang (150)",
    )
    _close(
        m["infeasibility_gap_ms"],
        m["pause_protect_min_ms"] - m["sla_max_hang_at_350ms"],
        "fig159/infeasibility_gap_ms",
    )


def _oracle_fig160(m: dict[str, Any], _root: Path) -> None:
    elos = m["bt_elo_sorted"]
    _require(
        len(elos) == 6 and all(a > b for a, b in zip(elos, elos[1:])),
        "fig160: BT-Elo rankings must be strictly descending",
    )
    _require(
        len(m["bt_ci_widths_sorted"]) == 6 and all(w > 0.0 for w in m["bt_ci_widths_sorted"]),
        "fig160: BT CI widths must be positive",
    )
    _require(
        m["bt_top_vs_second_separated"] is True and m["bt_second_vs_third_separated"] is False,
        "fig160: #1 vs #2 must be CI-separated while #2 vs #3 overlap",
    )
    _close(m["votes_for_10_elo"], 4 * m["votes_for_20_elo"], "fig160/fisher_4x_vote_scaling")
    _close(m["true_fad"], 1.25, "fig160/true_fad")
    _require(
        m["fad_rank_def_n8"] > m["fad_at_n40"] > m["fad_inf_extrap"] > 0.0,
        "fig160: finite-sample FAD positive bias must decay with n and 1/n extrapolation",
    )
    _require(
        abs(m["fad_inf_extrap"] - m["true_fad"]) < 0.1 * abs(m["fad_at_n40"] - m["true_fad"]),
        "fig160: 1/n FAD_inf extrapolation must eliminate >90% of n=40 finite-sample bias",
    )
    _require(m["fad_r2_fit"] > 0.99, "fig160: 1/n FAD linear fit R^2 must exceed 0.99")


def _oracle_fig161(m: dict[str, Any], _root: Path) -> None:
    _close(m["nyquist_min_rate_hz"], 2000.0 / 110.0, "fig161/nyquist_min_rate_hz", rtol=1e-3, atol=0.05)
    _close(m["counted_100hz"], 5, "fig161/counted_100hz")
    _close(m["counted_50hz"], 5, "fig161/counted_50hz")
    _require(
        m["counted_100hz"] == 5 and m["counted_12p5hz"] < 5 and m["counted_3hz"] <= 2,
        "fig161: sub-Nyquist pooling must under-count 5 rapid transients (3 Hz <= 2)",
    )
    _require(
        m["acc_n2_k1_pct"] > m["acc_n8_k1_pct"] > m["acc_n8_k4_pct"]
        and m["acc_n2_k1_pct"] > m["acc_n2_k4_pct"],
        "fig161: high event density (N=8) and polyphony (K=4) must both degrade counting accuracy",
    )


def _oracle_fig162(m: dict[str, Any], _root: Path) -> None:
    _close(m["snr_db_grid"], [-10.0, -5.0, 0.0, 5.0, 10.0], "fig162/snr_db_grid")
    _close(m["disc_halluc_pct"], [0.0, 0.0, 0.0, 0.0, 0.0], "fig162/disc_halluc_pct")
    selm, hyb = m["selm_halluc_pct"], m["hybrid_halluc_pct"]
    _require(
        len(selm) == 5 and all(a > b > 0.0 for a, b in zip(selm, selm[1:])),
        "fig162: discrete SELM hallucination must stay >0% and drop monotonically with SNR",
    )
    _require(
        all(s > h >= 0.0 for s, h in zip(selm, hyb)),
        "fig162: hybrid continuous input must strictly beat discrete SELM hallucination at every SNR",
    )
    _close(m["m5db_halluc_suppression_x"], selm[1] / hyb[1], "fig162/m5db_halluc_suppression_x", rtol=1e-2, atol=0.05)
    _require(
        m["m5db_selm_profile"][0] > m["m5db_disc_profile"][0]
        and m["m5db_selm_profile"][1] < m["m5db_disc_profile"][1],
        "fig162: URGENT rift requires SELM higher manifold naturalness yet worse signal recon than MMSE",
    )


def _oracle_fig163(m: dict[str, Any], _root: Path) -> None:
    _close(m["fixed_point_hz"], 16000.0 / (2.0 * math.pi), "fig163/fixed_point_hz", rtol=1e-4, atol=0.05)
    f1_exp = (16000.0 / (2.0 * math.pi)) * ((2.0 * math.pi * m["f1_orig_hz"] / 16000.0) ** 0.82)
    f3_exp = (16000.0 / (2.0 * math.pi)) * ((2.0 * math.pi * m["f3_orig_hz"] / 16000.0) ** 0.82)
    _close(m["f1_warped_alpha082_hz"], f1_exp, "fig163/f1_warped_alpha082_hz", rtol=1e-4, atol=0.05)
    _close(m["f3_warped_alpha082_hz"], f3_exp, "fig163/f3_warped_alpha082_hz", rtol=1e-4, atol=0.05)
    _require(
        m["f1_orig_hz"] < m["f1_warped_alpha082_hz"] < m["fixed_point_hz"] < m["f3_warped_alpha082_hz"] < m["f3_orig_hz"],
        "fig163: McAdams alpha=0.82 must warp both F1 and F3 toward the 1-rad fixed point",
    )
    _require(
        m["alpha082_ignorant_eer_pct"] > 50.0 and m["alpha082_informed_eer_pct"] < 15.0,
        "fig163: fixed alpha=0.82 must raise ignorant EER >50% yet collapse <15% under informed attacker",
    )
    _require(m["alpha082_utility_pct"] > 90.0, "fig163: alpha=0.82 acoustic utility must stay >90%")


def _oracle_fig164(m: dict[str, Any], _root: Path) -> None:
    _close(m["frames_60s"], 1500, "fig164/frames_60s")
    sig2 = m["sigma"] ** 2
    _close(m["open_loop_60s_var"], m["frames_60s"] * sig2, "fig164/open_loop_60s_var", rtol=1e-5, atol=1e-6)
    _close(m["open_loop_60s_rmse"], math.sqrt(m["open_loop_60s_var"]), "fig164/open_loop_60s_rmse", rtol=1e-4, atol=1e-4)
    for alpha, key in (
        (0.05, "dual_anchor_alpha005_asymp_var"),
        (0.15, "dual_anchor_alpha015_asymp_var"),
        (0.35, "dual_anchor_alpha035_asymp_var"),
    ):
        _close(m[key], sig2 / (2.0 * alpha - alpha * alpha), f"fig164/{key}", rtol=1e-4, atol=1e-6)
    _require(
        m["open_loop_60s_var"] > 100.0 * m["dual_anchor_alpha015_asymp_var"],
        "fig164: open-loop drift variance at 60 s must exceed dual-anchor steady bound by >100x",
    )
    _require(
        m["dual_anchor_alpha005_asymp_var"] > m["dual_anchor_alpha015_asymp_var"] > m["dual_anchor_alpha035_asymp_var"] > 0.0,
        "fig164: stronger anchor contraction alpha must strictly tighten steady-state drift variance",
    )
    _close(
        m["var_reduction_alpha015_at_60s_x"],
        m["open_loop_60s_var"] / m["dual_anchor_alpha015_asymp_var"],
        "fig164/var_reduction_alpha015_at_60s_x",
        rtol=1e-3,
        atol=0.1,
    )
    _close(m["ebu_r37_limit_ms"], 40.0, "fig164/ebu_r37_limit_ms")
    _require(
        m["avatarforcing_total_ms"] > m["ebu_r37_limit_ms"],
        "fig164: AvatarForcing streaming DiT total latency must exceed 40 ms EBU R37 lip-sync window",
    )


_REPORT_ORACLES: dict[FigureNumber, Callable[[dict[str, Any], Path], None]] = {
    0: _oracle_fig00,
    1: _oracle_fig01,
    2: _oracle_fig02,
    4: _oracle_fig04,
    10: _oracle_fig10,
    14: _oracle_fig14,
    15: _oracle_fig15,
    16: _oracle_fig16,
    18: _oracle_fig18,
    20: _oracle_fig20,
    22: _oracle_fig22,
    26: _oracle_fig26,
    27: _oracle_fig27,
    31: _oracle_fig31,
    37: _oracle_fig37,
    41: _oracle_fig41,
    43: _oracle_fig43,
    44: _oracle_fig44,
    47: _oracle_fig47,
    48: _oracle_fig48,
    50: _oracle_fig50,
    52: _oracle_fig52,
    56: _oracle_fig56,
    58: _oracle_fig58,
    60: _oracle_fig60,
    62: _oracle_fig62,
    65: _oracle_fig65,
    67: _oracle_fig67,
    68: _oracle_fig68,
    70: _oracle_fig70,
    72: _oracle_fig72,
    74: _oracle_fig74,
    75: _oracle_fig75,
    77: _oracle_fig77,
    78: _oracle_fig78,
    80: _oracle_fig80,
    "80b": _oracle_fig80b,
    81: _oracle_fig81,
    82: _oracle_fig82,
    "82b": _oracle_fig82b,
    83: _oracle_fig83,
    85: _oracle_fig85,
    86: _oracle_fig86,
    87: _oracle_fig87,
    155: _oracle_fig155,
    156: _oracle_fig156,
    157: _oracle_fig157,
    158: _oracle_fig158,
    159: _oracle_fig159,
    160: _oracle_fig160,
    161: _oracle_fig161,
    162: _oracle_fig162,
    163: _oracle_fig163,
    164: _oracle_fig164,
}


# ---------------------------------------------------------------------------
# Core Verification Functions (Publicly Importable)
# ---------------------------------------------------------------------------


def verify_png_provenance(
    path: Path,
    contract: FigureContract,
    *,
    is_en: bool,
    root: Path = ROOT,
    sha_cache: dict[Path, str] | None = None,
) -> tuple[dict[str, str], int]:
    """Verify one PNG file's header, dimensions, mode, tEXt keys, and live digests.

    Returns ``(text_metadata, live_digests_checked)`` or raises ``ValueError``.
    """
    edition = "EN" if is_en else "ZH"
    label = f"{edition}:{contract.filename}"
    root_path = Path(root).resolve()
    checked_path = validate_parent_chain(path)
    if not checked_path.is_file():
        raise ValueError(f"{label}: missing PNG file at {checked_path}")

    raw = checked_path.read_bytes()
    if len(raw) < len(PNG_SIGNATURE) or not raw.startswith(PNG_SIGNATURE):
        raise ValueError(f"{label}: invalid PNG magic signature")

    try:
        with Image.open(checked_path) as probe:
            probe.verify()
    except Exception as exc:
        raise ValueError(f"{label}: Pillow Image.verify() failed: {exc}") from exc

    with Image.open(checked_path) as img:
        if img.format != "PNG":
            raise ValueError(f"{label}: expected PNG format, got {img.format!r}")
        width, height = img.size
        if width < MIN_PNG_WIDTH or height < MIN_PNG_HEIGHT:
            raise ValueError(
                f"{label}: dimensions {width}x{height} below minimum "
                f"{MIN_PNG_WIDTH}x{MIN_PNG_HEIGHT}"
            )
        mode = img.mode
        if contract.kind == "concept":
            if mode != "P":
                raise ValueError(
                    f"{label}: concept diagram must be palette-quantized (mode='P'), got {mode!r}"
                )
            palette = img.getpalette()
            color_count = len(palette) // 3 if palette else 0
            if not (1 <= color_count <= MAX_CONCEPT_PALETTE_COLORS):
                raise ValueError(
                    f"{label}: concept palette has {color_count} colors "
                    f"(expected 1..{MAX_CONCEPT_PALETTE_COLORS})"
                )
        elif mode not in {"RGB", "RGBA", "P"}:
            raise ValueError(f"{label}: unexpected quantitative PNG mode {mode!r}")

        raw_info = dict(img.info)

    text_info: dict[str, str] = {}
    for key, val in raw_info.items():
        if key in PNG_STANDARD_INFO_KEYS:
            continue
        if not isinstance(val, str):
            raise ValueError(f"{label}: non-string provenance chunk {key!r} ({type(val).__name__})")
        text_info[key] = val

    base_keys = ZH_QUANT_TEXT_KEYS if contract.kind == "quant" else ZH_CONCEPT_TEXT_KEYS
    expected_keys = base_keys | EN_EXTRA_TEXT_KEYS if is_en else base_keys
    actual_keys = frozenset(text_info.keys())
    if actual_keys != expected_keys:
        missing = sorted(expected_keys - actual_keys)
        extra = sorted(actual_keys - expected_keys)
        raise ValueError(
            f"{label}: tEXt provenance key set differs (missing={missing}, extra={extra})"
        )

    digests_checked = 0

    if text_info["FigureFilename"] != contract.filename:
        raise ValueError(
            f"{label}: FigureFilename={text_info['FigureFilename']!r} != {contract.filename!r}"
        )
    if text_info["SourceScript"] != contract.source_script:
        raise ValueError(
            f"{label}: SourceScript={text_info['SourceScript']!r} != {contract.source_script!r}"
        )

    src_sha_meta = text_info["SourceScriptSHA256"]
    src_dig_meta = text_info["SourceScriptDigest"]
    if not SHA256_HEX_RE.match(src_sha_meta):
        raise ValueError(f"{label}: malformed SourceScriptSHA256={src_sha_meta!r}")
    if not DIGEST16_HEX_RE.match(src_dig_meta):
        raise ValueError(f"{label}: malformed SourceScriptDigest={src_dig_meta!r}")

    live_src_sha = _sha256_file(root_path / contract.source_script, sha_cache)
    digests_checked += 1
    if src_sha_meta != live_src_sha:
        raise ValueError(
            f"{label}: stale SourceScriptSHA256 (embedded={src_sha_meta[:16]}.., "
            f"live={live_src_sha[:16]}.. for {contract.source_script})"
        )
    if src_dig_meta != live_src_sha[:16]:
        raise ValueError(
            f"{label}: stale SourceScriptDigest (embedded={src_dig_meta}, live={live_src_sha[:16]})"
        )

    gen_inputs = strict_json_loads(text_info["GeneratorInputs"])
    if not isinstance(gen_inputs, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in gen_inputs.items()
    ):
        raise ValueError(f"{label}: GeneratorInputs must be a JSON object of string digests")
    expected_input_set = set(contract.expected_inputs)
    if set(gen_inputs.keys()) != expected_input_set:
        raise ValueError(
            f"{label}: GeneratorInputs keys {sorted(gen_inputs.keys())} != "
            f"{sorted(expected_input_set)}"
        )
    for rel_path, embedded_sha in gen_inputs.items():
        if not SHA256_HEX_RE.match(embedded_sha):
            raise ValueError(f"{label}: malformed GeneratorInputs digest for {rel_path}")
        dep_ok, live_dep_sha = _generator_input_matches(
            rel_path, embedded_sha, root_path / rel_path, sha_cache
        )
        digests_checked += 1
        if not dep_ok:
            raise ValueError(
                f"{label}: stale GeneratorInputs digest for {rel_path} "
                f"(embedded={embedded_sha[:16]}.., live={live_dep_sha[:16]}..)"
            )

    if contract.kind == "quant":
        assert contract.report_path is not None
        if text_info["NumericalReport"] != contract.report_path:
            raise ValueError(
                f"{label}: NumericalReport={text_info['NumericalReport']!r} != "
                f"{contract.report_path!r}"
            )
        rep_sha_meta = text_info["NumericalReportDigest"]
        if not SHA256_HEX_RE.match(rep_sha_meta):
            raise ValueError(f"{label}: malformed NumericalReportDigest={rep_sha_meta!r}")
        live_rep_sha = _sha256_file(root_path / contract.report_path, sha_cache)
        digests_checked += 1
        if rep_sha_meta != live_rep_sha:
            raise ValueError(
                f"{label}: stale NumericalReportDigest for {contract.report_path} "
                f"(embedded={rep_sha_meta[:16]}.., live={live_rep_sha[:16]}..)"
            )

    if is_en:
        for key, val in text_info.items():
            _check_no_cjk_in_strings(key, f"{label}/tEXt_key")
            _check_no_cjk_in_strings(val, f"{label}/tEXt/{key}")
        if text_info["TranslationScript"] != EN_TRANSLATION_SCRIPT:
            raise ValueError(
                f"{label}: TranslationScript={text_info['TranslationScript']!r} != "
                f"{EN_TRANSLATION_SCRIPT!r}"
            )
        live_trans_sha = _sha256_file(root_path / EN_TRANSLATION_SCRIPT, sha_cache)
        digests_checked += 1
        if text_info["TranslationScriptSHA256"] != live_trans_sha:
            raise ValueError(
                f"{label}: stale TranslationScriptSHA256 "
                f"(embedded={text_info['TranslationScriptSHA256'][:16]}.., live={live_trans_sha[:16]}..)"
            )
        if text_info["TranslationScriptDigest"] != live_trans_sha[:16]:
            raise ValueError(
                f"{label}: stale TranslationScriptDigest "
                f"(embedded={text_info['TranslationScriptDigest']}, live={live_trans_sha[:16]})"
            )
        live_table_sha = _sha256_file(root_path / EN_TRANSLATION_TABLE, sha_cache)
        digests_checked += 1
        if text_info["TranslationTableSHA256"] != live_table_sha:
            raise ValueError(
                f"{label}: stale TranslationTableSHA256 "
                f"(embedded={text_info['TranslationTableSHA256'][:16]}.., live={live_table_sha[:16]}..)"
            )
        if text_info["TranslationTableDigest"] != live_table_sha[:16]:
            raise ValueError(
                f"{label}: stale TranslationTableDigest "
                f"(embedded={text_info['TranslationTableDigest']}, live={live_table_sha[:16]})"
            )

    return text_info, digests_checked


def validate_single_report(
    number: FigureNumber,
    report: dict[str, Any],
    *,
    root: Path | str = ROOT,
    sha_cache: dict[Path, str] | None = None,
) -> tuple[int, bool, int]:
    """Validate one parsed numerical report against hardcoded baselines and oracles.

    Returns ``(numeric_schema_paths_checked, oracle_ran, live_digests_checked)``.
    """
    tag = _fig_tag(number)
    root_path = Path(root).resolve()
    contract = CONTRACTS_BY_NUMBER.get(number)
    if contract is None or contract.kind != "quant":
        raise ValueError(f"{tag}: not a quantitative report figure")
    if type(report) is not dict:
        raise ValueError(f"{tag}: report root must be a JSON object")

    _finite_tree(report, tag)

    actual_top = frozenset(report.keys())
    if actual_top != REPORT_TOP_LEVEL_KEYS:
        missing = sorted(REPORT_TOP_LEVEL_KEYS - actual_top)
        extra = sorted(actual_top - REPORT_TOP_LEVEL_KEYS)
        raise ValueError(
            f"{tag}: top-level keys differ (missing={missing}, extra={extra})"
        )

    _close(report["schema_version"], 1, f"{tag}/schema_version")
    _close(report["figure"], contract.filename, f"{tag}/figure")
    _close(report["chapter"], contract.chapter, f"{tag}/chapter")
    _close(report["seed"], contract.expected_seed, f"{tag}/seed")
    _close(report["source_script"], contract.source_script, f"{tag}/source_script")

    digests_checked = 0
    src_sha = report["source_script_sha256"]
    if type(src_sha) is not str or not SHA256_HEX_RE.match(src_sha):
        raise ValueError(f"{tag}: malformed source_script_sha256")
    live_src_sha = _sha256_file(root_path / contract.source_script, sha_cache)
    digests_checked += 1
    if src_sha != live_src_sha:
        raise ValueError(
            f"{tag}: stale report source_script_sha256 "
            f"(report={src_sha[:16]}.., live={live_src_sha[:16]}..)"
        )

    gen_inputs = report["generator_inputs"]
    if type(gen_inputs) is not dict:
        raise ValueError(f"{tag}: generator_inputs must be a dict")
    if set(gen_inputs.keys()) != set(contract.expected_inputs):
        raise ValueError(
            f"{tag}: generator_inputs keys {sorted(gen_inputs.keys())} != "
            f"{sorted(contract.expected_inputs)}"
        )
    for rel_path, embedded_sha in gen_inputs.items():
        if type(embedded_sha) is not str or not SHA256_HEX_RE.match(embedded_sha):
            raise ValueError(f"{tag}: malformed generator_inputs digest for {rel_path}")
        dep_ok, live_dep_sha = _generator_input_matches(
            rel_path, embedded_sha, root_path / rel_path, sha_cache
        )
        digests_checked += 1
        if not dep_ok:
            raise ValueError(
                f"{tag}: stale generator_inputs digest for {rel_path} "
                f"(report={embedded_sha[:16]}.., live={live_dep_sha[:16]}..)"
            )

    metrics = report["metrics"]
    if type(metrics) is not dict or not metrics:
        raise ValueError(f"{tag}: metrics must be a non-empty JSON object")

    schema_paths = _check_numeric_schema(number, metrics)

    oracle = _REPORT_ORACLES.get(number)
    oracle_ran = False
    if oracle is not None:
        oracle(metrics, root_path)
        oracle_ran = True

    return schema_paths, oracle_ran, digests_checked


def _check_en_translation_table(root: Path, errors: list[str]) -> None:
    """Verify scripts/figure_en_translations.json parses strictly with zero CJK in EN values."""
    table_path = root / EN_TRANSLATION_TABLE
    try:
        checked = validate_parent_chain(table_path)
        data = strict_json_loads(checked.read_bytes())
        if type(data) is not dict or set(data.keys()) != {
            "schema_version",
            "exact",
            "figure_overrides",
        }:
            raise ValueError("figure_en_translations.json top-level schema differs")
        exact = data["exact"]
        overrides = data["figure_overrides"]
        if type(exact) is not dict or not exact:
            raise ValueError("figure_en_translations.json 'exact' map must be non-empty")
        if type(overrides) is not dict:
            raise ValueError("figure_en_translations.json 'figure_overrides' must be a dict")
        # Check every translated EN value (keys are ZH source strings; values must have zero CJK)
        for zh_key, en_val in exact.items():
            if type(zh_key) is not str or type(en_val) is not str:
                raise ValueError("figure_en_translations.json 'exact' entries must be str->str")
            _check_no_cjk_in_strings(en_val, f"figure_en_translations/exact[{zh_key[:24]!r}]")
        for fig_key, fig_map in overrides.items():
            if type(fig_key) is not str or type(fig_map) is not dict:
                raise ValueError(f"figure_en_translations.json invalid override for {fig_key!r}")
            for zh_key, en_val in fig_map.items():
                if type(zh_key) is not str or type(en_val) is not str:
                    raise ValueError(f"figure_en_translations.json override {fig_key!r} must be str->str")
                _check_no_cjk_in_strings(
                    en_val, f"figure_en_translations/overrides/{fig_key}[{zh_key[:24]!r}]"
                )
    except Exception as exc:
        errors.append(f"EN translation table ({EN_TRANSLATION_TABLE}): {exc}")


def _check_book_manifest_consistency(root: Path, errors: list[str]) -> None:
    """Cross-check scripts/book_manifest.json figure registry against hardcoded baseline."""
    manifest_path = root / BOOK_MANIFEST_REL
    try:
        checked = validate_parent_chain(manifest_path)
        manifest = strict_json_loads(checked.read_bytes())
        floors = manifest.get("quality_floors") if isinstance(manifest.get("quality_floors"), dict) else {}
        min_figures = int(floors.get("min_figures", 156))
        min_quant_reports = int(floors.get("min_quant_reports", 90))
        figs = manifest.get("figures")
        if not isinstance(figs, list):
            raise ValueError("manifest 'figures' must be a list")
        if len(figs) < min_figures:
            raise ValueError(
                f"manifest declares {len(figs)} figures, below quality_floors.min_figures={min_figures}"
            )
        if len(QUANT_CONTRACTS) < min_quant_reports:
            raise ValueError(
                f"QUANT_CONTRACTS declares {len(QUANT_CONTRACTS)} reports, below quality_floors.min_quant_reports={min_quant_reports}"
            )
        if len(figs) != EXPECTED_TOTAL_FIGURES:
            raise ValueError(
                f"manifest declares {len(figs)} figures, expected {EXPECTED_TOTAL_FIGURES} registered FIGURE_CONTRACTS"
            )
        seen_names: set[str] = set()
        for entry in figs:
            if not isinstance(entry, dict):
                raise ValueError("manifest figure entry must be a dict")
            file_rel = entry.get("file", "")
            fname = Path(file_rel).name
            contract = CONTRACTS_BY_FILENAME.get(fname)
            if contract is None:
                raise ValueError(f"manifest declares unknown figure {file_rel!r}")
            if fname in seen_names:
                raise ValueError(f"manifest duplicates figure {fname!r}")
            seen_names.add(fname)
            if file_rel != f"figures/{contract.filename}":
                raise ValueError(f"manifest path mismatch for {fname}: {file_rel!r}")
            if entry.get("script") != contract.source_script:
                raise ValueError(
                    f"manifest script mismatch for {fname}: "
                    f"{entry.get('script')!r} != {contract.source_script!r}"
                )
            if entry.get("authored") is not True:
                raise ValueError(f"manifest figure {fname} is not marked authored=true")
        if seen_names != set(CONTRACTS_BY_FILENAME.keys()):
            missing = sorted(set(CONTRACTS_BY_FILENAME.keys()) - seen_names)
            raise ValueError(f"manifest missing figures: {missing[:5]}")
    except Exception as exc:
        errors.append(f"Manifest cross-check ({BOOK_MANIFEST_REL}): {exc}")


def run_portable_figure_report_checks(
    root: Path | str = ROOT,
    *,
    check_en: bool = True,
) -> dict[str, Any]:
    """Run all independent hardcoded-baseline figure and numerical-report checks.

    Returns a JSON-serializable summary dictionary with ``ok``, ``expected``,
    ``verified``, ``error_count``, and ``errors``.
    """
    root_path = Path(root).resolve()
    errors: list[str] = []
    sha_cache: dict[Path, str] = {}

    # 0. Self-consistency guard on registered figure contracts & numeric schemas
    actual_ids = [c.number for c in FIGURE_CONTRACTS]
    quant_ids = {c.number for c in QUANT_CONTRACTS}
    if (
        len(FIGURE_CONTRACTS) != EXPECTED_QUANT_FIGURES + EXPECTED_CONCEPT_FIGURES
        or len(actual_ids) != len(set(actual_ids))
        or set(_REPORT_NUMERIC_SCHEMAS.keys()) != quant_ids
        or not all(c.filename.startswith(f"{_fig_tag(c.number)}_") for c in FIGURE_CONTRACTS)
    ):
        errors.append("Internal figure contract catalog integrity check failed")
        return {
            "ok": False,
            "root": str(root_path),
            "check_en": check_en,
            "expected": {
                "total_figures": EXPECTED_TOTAL_FIGURES,
                "quant_figures": EXPECTED_QUANT_FIGURES,
                "concept_figures": EXPECTED_CONCEPT_FIGURES,
                "reports": EXPECTED_REPORT_COUNT,
                "en_figures": EXPECTED_TOTAL_FIGURES if check_en else 0,
            },
            "verified": {},
            "error_count": len(errors),
            "errors": errors,
        }

    expected_filenames = {c.filename for c in FIGURE_CONTRACTS}
    expected_report_rels = {c.report_path for c in QUANT_CONTRACTS if c.report_path is not None}

    # 1. Hardcoded directory & report inventory checks (no glob-derived counts!)
    try:
        _check_ordinary_png_directory(root_path / "figures", expected_filenames, "figures/")
    except Exception as exc:
        errors.append(str(exc))

    if check_en:
        try:
            _check_ordinary_png_directory(root_path / "figures_en", expected_filenames, "figures_en/")
        except Exception as exc:
            errors.append(str(exc))

    try:
        chapters_root = validate_parent_chain(root_path / "codes" / "chapters")
        actual_report_rels = {
            p.relative_to(root_path).as_posix()
            for p in chapters_root.glob("*/reports/figure*.json")
        }
        if actual_report_rels != expected_report_rels:
            missing = sorted(expected_report_rels - actual_report_rels)
            extra = sorted(actual_report_rels - expected_report_rels)
            errors.append(
                f"codes/chapters/*/reports/figure*.json: inventory differs from hardcoded "
                f"{EXPECTED_REPORT_COUNT} baseline (actual={len(actual_report_rels)}, "
                f"missing={missing[:5]}, extra={extra[:5]})"
            )
    except Exception as exc:
        errors.append(f"Report inventory scan failed: {exc}")

    # 2. Cross-check book_manifest.json and EN translation table
    _check_book_manifest_consistency(root_path, errors)
    if check_en:
        _check_en_translation_table(root_path, errors)

    # 3. Verify all JSON numerical reports (strict JSON, live digests, schemas, oracles)
    reports_verified = 0
    oracles_verified = 0
    numeric_schema_paths = 0
    live_digests_checked = 0

    for contract in QUANT_CONTRACTS:
        assert contract.report_path is not None
        report_file = root_path / contract.report_path
        try:
            checked = validate_parent_chain(report_file)
            parsed = strict_json_loads(checked.read_bytes())
            paths_n, oracle_ran, digs_n = validate_single_report(
                contract.number,
                parsed,
                root=root_path,
                sha_cache=sha_cache,
            )
            reports_verified += 1
            numeric_schema_paths += paths_n
            live_digests_checked += digs_n
            if oracle_ran:
                oracles_verified += 1
        except Exception as exc:
            errors.append(f"Report {contract.report_path}: {exc}")

    # 4. Verify all ZH PNGs and (when enabled) all EN PNGs + ZH/EN provenance parity
    zh_quant_ok = 0
    zh_concept_ok = 0
    en_quant_ok = 0
    en_concept_ok = 0
    zh_meta_by_num: dict[FigureNumber, dict[str, str]] = {}

    for contract in FIGURE_CONTRACTS:
        zh_path = root_path / "figures" / contract.filename
        try:
            zh_meta, digs_n = verify_png_provenance(
                zh_path,
                contract,
                is_en=False,
                root=root_path,
                sha_cache=sha_cache,
            )
            zh_meta_by_num[contract.number] = zh_meta
            live_digests_checked += digs_n
            if contract.kind == "quant":
                zh_quant_ok += 1
            else:
                zh_concept_ok += 1
        except Exception as exc:
            errors.append(str(exc))

    if check_en:
        shared_keys = (
            "FigureFilename",
            "SourceScript",
            "SourceScriptDigest",
            "SourceScriptSHA256",
            "GeneratorInputs",
            "NumericalReport",
            "NumericalReportDigest",
        )
        for contract in FIGURE_CONTRACTS:
            en_path = root_path / "figures_en" / contract.filename
            try:
                en_meta, digs_n = verify_png_provenance(
                    en_path,
                    contract,
                    is_en=True,
                    root=root_path,
                    sha_cache=sha_cache,
                )
                live_digests_checked += digs_n
                zh_meta = zh_meta_by_num.get(contract.number)
                if zh_meta is not None:
                    for key in shared_keys:
                        if zh_meta.get(key) != en_meta.get(key):
                            raise ValueError(
                                f"EN:{contract.filename}: provenance parity mismatch vs ZH on {key}"
                            )
                if contract.kind == "quant":
                    en_quant_ok += 1
                else:
                    en_concept_ok += 1
            except Exception as exc:
                errors.append(str(exc))

    return {
        "ok": len(errors) == 0,
        "root": str(root_path),
        "check_en": check_en,
        "expected": {
            "total_figures": EXPECTED_TOTAL_FIGURES,
            "quant_figures": EXPECTED_QUANT_FIGURES,
            "concept_figures": EXPECTED_CONCEPT_FIGURES,
            "reports": EXPECTED_REPORT_COUNT,
            "en_figures": EXPECTED_TOTAL_FIGURES if check_en else 0,
        },
        "verified": {
            "zh_figures": zh_quant_ok + zh_concept_ok,
            "zh_quant_figures": zh_quant_ok,
            "zh_concept_figures": zh_concept_ok,
            "en_figures": en_quant_ok + en_concept_ok,
            "en_quant_figures": en_quant_ok,
            "en_concept_figures": en_concept_ok,
            "reports": reports_verified,
            "report_oracles": oracles_verified,
            "numeric_schema_paths": numeric_schema_paths,
            "live_digests_checked": live_digests_checked,
        },
        "error_count": len(errors),
        "errors": errors,
    }


def check_portable_figure_reports(
    errors: list[str],
    *,
    root: Path | str = ROOT,
    check_en: bool = True,
) -> dict[str, Any]:
    """Append any verification failures to ``errors`` and return the summary dict."""
    summary = run_portable_figure_report_checks(root=root, check_en=check_en)
    errors.extend(summary["errors"])
    return summary


# ---------------------------------------------------------------------------
# Hardcoded Per-Report Numeric Field/Type Schema Catalog (99 Reports, 729 Paths)
# ---------------------------------------------------------------------------
# Rejects unreviewed new numeric fields, removed fields, and bool/int/float
# substitutions across every quantitative figure report (fig00..fig87 excl. 05/57b + 80b/82b + 155..164).

_REPORT_NUMERIC_SCHEMA_TEXT: dict[FigureNumber, str] = {
    0: """
        f:/cascaded_v2v_ms
        f:/duplex_v2v_ms
        f:/modality_ladder_rates_hz/log_mel
        f:/modality_ladder_rates_hz/neural_codec
        f:/modality_ladder_rates_hz/pcm_24k
        f:/modality_ladder_rates_hz/spoken_text
        f:/modality_ladder_rates_hz/ssl
        i:/rvq_rows/*/Q
        f:/rvq_rows/*/bitrate_bps
        f:/rvq_rows/*/mel_snr_db
        f:/v2v_speedup
    """,
    1: """
        i:/bits/*
        f:/f_alias_hz
        f:/f_nyq_hz
        f:/f_s_hz
        f:/f_true_hz
        f:/sample_points_alias_max_diff
        f:/sqnr_empirical_db/*
        f:/sqnr_max_abs_diff_db
        f:/sqnr_theoretical_db/*
    """,
    2: """
        f:/cola_interior_window_sq_sum/H_100/max
        f:/cola_interior_window_sq_sum/H_100/mean
        f:/cola_interior_window_sq_sum/H_100/min
        f:/cola_interior_window_sq_sum/H_160/max
        f:/cola_interior_window_sq_sum/H_160/mean
        f:/cola_interior_window_sq_sum/H_160/min
        f:/cola_interior_window_sq_sum/H_200/max
        f:/cola_interior_window_sq_sum/H_200/mean
        f:/cola_interior_window_sq_sum/H_200/min
        f:/log_mel_p08
        f:/log_mel_p99
        i:/log_mel_shape/*
        i:/mel_filterbank_shape/*
        f:/stft_istft_interior_rms_error
    """,
    3: """
        f:/dilated_rf_ms/*
        f:/dilated_stride_ms/*
        f:/frontends/*/local_rf_ms
        f:/frontends/*/stride_ms
        f:/hubert_rf_ms/*
        f:/hubert_stride_ms/*
        i:/layers/*
    """,
    4: """
        i:/d_head
        f:/kv_cache_gib_b1_32l_bf16/12p5hz_gqa8/10m_gib
        f:/kv_cache_gib_b1_32l_bf16/12p5hz_gqa8/30m_gib
        f:/kv_cache_gib_b1_32l_bf16/12p5hz_gqa8/60m_gib
        f:/kv_cache_gib_b1_32l_bf16/12p5hz_mha32/10m_gib
        f:/kv_cache_gib_b1_32l_bf16/12p5hz_mha32/30m_gib
        f:/kv_cache_gib_b1_32l_bf16/12p5hz_mha32/60m_gib
        f:/kv_cache_gib_b1_32l_bf16/50hz_gqa8/10m_gib
        f:/kv_cache_gib_b1_32l_bf16/50hz_gqa8/30m_gib
        f:/kv_cache_gib_b1_32l_bf16/50hz_gqa8/60m_gib
        f:/kv_cache_gib_b1_32l_bf16/50hz_mha32/10m_gib
        f:/kv_cache_gib_b1_32l_bf16/50hz_mha32/30m_gib
        f:/kv_cache_gib_b1_32l_bf16/50hz_mha32/60m_gib
        f:/rope_inner_products/base_10000/lag_0
        f:/rope_inner_products/base_10000/lag_128
        f:/rope_inner_products/base_10000/lag_255
        f:/rope_inner_products/base_10000/lag_32
        f:/rope_inner_products/base_10000/lag_64
        f:/rope_inner_products/base_100000/lag_0
        f:/rope_inner_products/base_100000/lag_128
        f:/rope_inner_products/base_100000/lag_255
        f:/rope_inner_products/base_100000/lag_32
        f:/rope_inner_products/base_100000/lag_64
        f:/rope_inner_products/base_1000000/lag_0
        f:/rope_inner_products/base_1000000/lag_128
        f:/rope_inner_products/base_1000000/lag_255
        f:/rope_inner_products/base_1000000/lag_32
        f:/rope_inner_products/base_1000000/lag_64
    """,
    6: """
        f:/max_to_min_ratio
        f:/operating_points/*/frame_rate_hz
        f:/operating_points/*/min_delay_ms
        f:/rungs/*/rate_hz
    """,
    7: """
        f:/quadratic_flops_multipliers/*/flops_mult_vs_text
        f:/quadratic_flops_multipliers/*/rate_hz
        f:/tokens_by_duration/*/rate_hz
        f:/tokens_by_duration/*/tokens_10m
        f:/tokens_by_duration/*/tokens_1m
        f:/tokens_by_duration/*/tokens_60m
    """,
    8: """
        f:/s2t_vs_s2s_bigbench_audio/*/gap_pp
        f:/s2t_vs_s2s_bigbench_audio/*/s2s_pct
        f:/s2t_vs_s2s_bigbench_audio/*/s2t_pct
        f:/voice_tax_benchmarks/*/drop_pp
        f:/voice_tax_benchmarks/*/text_pct
        f:/voice_tax_benchmarks/*/voice_pct
    """,
    9: """
        f:/htk_band39_gain_db
        f:/max_band_gain_diff_db
        f:/normalized_mel_warp/1000Hz/htk
        f:/normalized_mel_warp/1000Hz/slaney
        f:/normalized_mel_warp/2000Hz/htk
        f:/normalized_mel_warp/2000Hz/slaney
        f:/normalized_mel_warp/4000Hz/htk
        f:/normalized_mel_warp/4000Hz/slaney
        f:/normalized_mel_warp/8000Hz/htk
        f:/normalized_mel_warp/8000Hz/slaney
        f:/slaney_band39_gain_db
    """,
    10: """
        f:/architectures/*/overlap_ratio
        f:/architectures/*/receptive_field_ms
        f:/architectures/*/stride_ms
    """,
    11: """
        i:/k_sweep/*
        f:/k_sweep_mse/*
        f:/k_sweep_purity_pct/*
        i:/layers/*
        f:/phoneme_purity_pct/*
        f:/speaker_purity_pct/*
    """,
    12: """
        f:/projectors/*/attn_flops_saving_x
        f:/projectors/*/rate_hz
        f:/projectors/*/tokens_per_min
    """,
    13: """
        f:/encoders/*/compression_x
        f:/encoders/*/llm_hz
        f:/encoders/*/native_hz
    """,
    14: """
        f:/cumulative_snr_db/*
        f:/geometric_decay_rho
        f:/marginal_delta_snr_db/*
        i:/q_levels/*
        f:/residual_energy_fraction/*
    """,
    15: """
        f:/entropy_ema_pct/*
        f:/entropy_fsq_pct/*
        f:/entropy_vanilla_pct/*
        f:/final_entropy_pct/ema_reset
        f:/final_entropy_pct/fsq
        f:/final_entropy_pct/vanilla
        f:/final_util_pct/ema_reset
        f:/final_util_pct/fsq
        f:/final_util_pct/vanilla
        i:/steps/*
        f:/util_ema_pct/*
        f:/util_fsq_pct/*
        f:/util_vanilla_pct/*
    """,
    16: """
        f:/configs/*/pesq_wb
        f:/configs/*/stoi
        f:/configs/*/token_rate_hz
        f:/configs/*/utmos
        f:/matched_pesq_gap
    """,
    17: """
        f:/codecs/*/bitrate_kbps
        b:/codecs/*/causal_streaming
        f:/codecs/*/pesq_wb
        f:/pareto_frontier/*/bitrate_kbps
        f:/pareto_frontier/*/pesq_wb
    """,
    18: """
        i:/boundary_sample
        f:/causal_ring_buffer_max_abs_err
        f:/naive_boundary_jump_abs
        f:/ola_boundary_error_db/*
        f:/ola_boundary_jump_abs
        f:/ola_extra_compute_pct/*
        f:/ola_overlap_pct/*
        i:/sample_rate_hz
    """,
    19: """
        f:/nfe_compute_scaling/causal_conv_x/*
        f:/nfe_compute_scaling/dit_cfg_x/*
        f:/nfe_compute_scaling/dit_single_x/*
        i:/nfe_compute_scaling/nfes/*
        f:/systems_latency_ms/*/compute_ms
        f:/systems_latency_ms/*/frame_ms
        f:/systems_latency_ms/*/lookahead_ms
        f:/systems_latency_ms/*/total_ms
    """,
    20: """
        f:/frame_rate_hz
        i:/q_codebooks
        i:/steps_at_60s/delay
        i:/steps_at_60s/flatten
        i:/steps_at_60s/parallel
        f:/t10s_patterns/*/attn_flops_mult
        f:/t10s_patterns/*/first_frame_lag_ms
    """,
    21: """
        i:/aud12_tick_count
        i:/aud25_tick_count
        f:/duration_s
        i:/mrope_section/*
        f:/tick_ms
        i:/vid2_ticks/*
        f:/wavelength_ranges_ticks/H/*
        f:/wavelength_ranges_ticks/T/*
        f:/wavelength_ranges_ticks/W/*
    """,
    22: """
        f:/at_30min_gib/dual_full
        f:/at_30min_gib/hybrid_3to1
        f:/at_30min_gib/moshi_cap
        f:/at_30min_gib/moshi_uncapped
        f:/at_60min_gib/dual_full
        f:/at_60min_gib/hybrid_3to1
        f:/at_60min_gib/moshi_cap
        f:/at_60min_gib/moshi_uncapped
        i:/concurrency
        f:/deltanet_const_gib
    """,
    23: """
        f:/models/*/active_b
        f:/models/*/active_pct
        f:/models/*/bf16_vram_gb
        b:/models/*/is_moe
        f:/models/*/total_b
    """,
    24: """
        f:/audio_landscape/*/mmau_pct
        b:/audio_landscape/*/open_weights
        f:/audio_landscape/*/voicebench
        f:/av_landscape/*/daily_omni_pct
        b:/av_landscape/*/open_weights
        f:/av_landscape/*/worldsense_pct
    """,
    25: """
        f:/mandarin_cer_pct/*/aishell2
        f:/mandarin_cer_pct/*/wenetspeech_meeting
        f:/mandarin_cer_pct/*/wenetspeech_net
        f:/silence_hallucination_prob_pct/at_15s/aed_novad
        f:/silence_hallucination_prob_pct/at_15s/ctc_rnnt
        f:/silence_hallucination_prob_pct/at_15s/llm_novad
        f:/silence_hallucination_prob_pct/at_15s/vad_gated_llm
        f:/silence_hallucination_prob_pct/at_25s/aed_novad
        f:/silence_hallucination_prob_pct/at_25s/ctc_rnnt
        f:/silence_hallucination_prob_pct/at_25s/llm_novad
        f:/silence_hallucination_prob_pct/at_25s/vad_gated_llm
    """,
    26: """
        f:/open_asr_ranking/*/macro_wer_pct
        f:/rtfx_pareto/*/macro_wer_pct
        f:/rtfx_pareto/*/rtfx
    """,
    27: """
        f:/joiner_steps_at_30s/rnnt
        f:/joiner_steps_at_30s/tdt_d2
        f:/joiner_steps_at_30s/tdt_d4
        f:/joiner_steps_at_30s/tdt_d4_reduction_pct
        f:/x_asr_chunk_eval/*/ls_clean_wer
        f:/x_asr_chunk_eval/*/ls_other_wer
        f:/x_asr_chunk_eval/*/ws_meeting_cer
        f:/x_asr_chunk_eval/*/ws_net_cer
    """,
    28: """
        f:/accuracy_calibrated/*
        f:/accuracy_uncalibrated/*
        f:/confidence_bins/*
        f:/ece_calibrated
        f:/ece_uncalibrated
        f:/stabilizer_configs/*/avg_lag_ms
        f:/stabilizer_configs/*/flicker_rate_pct
        i:/stabilizer_configs/*/repeat_k
        i:/stabilizer_configs/*/window
    """,
    29: """
        f:/al_equal_s/*
        f:/al_long_1p3x_s/*
        f:/al_short_0p7x_s/*
        f:/emma_pareto/bleu/*
        f:/emma_pareto/laal_s/*
        i:/ks/*
        f:/laal_short_0p7x_s/*
        f:/offline_ceiling_bleu
        f:/waitk_pareto/bleu/*
        f:/waitk_pareto/laal_s/*
    """,
    30: """
        f:/fail_rate_at_T0p8_pct/12p5hz_multicodebook
        f:/fail_rate_at_T0p8_pct/25hz_fsq
        f:/fail_rate_at_T0p8_pct/75hz_flatten
        f:/mean_entropy_loop_post50_nats
        f:/mean_entropy_ras_nats
    """,
    31: """
        f:/err_curved_euler/*
        f:/err_curved_midpoint/*
        f:/err_meanflow/*
        f:/err_ot_cfm_euler/*
        i:/modes_latency/*/effective_nfe
        f:/modes_latency/*/latency_ms
        i:/nfes/*
    """,
    32: """
        f:/min_rms_distortion_db
        f:/min_rms_distortion_w
        f:/peak_envelope_db_by_w/w_1.0
        f:/peak_envelope_db_by_w/w_2.0
        f:/peak_envelope_db_by_w/w_5.0
        f:/peak_envelope_db_by_w/w_8.0
        f:/sample_points/w_1.0/align_score_pct
        f:/sample_points/w_1.0/rms_dist_db
        f:/sample_points/w_2.0/align_score_pct
        f:/sample_points/w_2.0/rms_dist_db
        f:/sample_points/w_5.0/align_score_pct
        f:/sample_points/w_5.0/rms_dist_db
        f:/sample_points/w_8.0/align_score_pct
        f:/sample_points/w_8.0/rms_dist_db
    """,
    33: """
        b:/en_zh_intelligibility/*/open_weights
        f:/en_zh_intelligibility/*/test_en_wer_pct
        f:/en_zh_intelligibility/*/test_zh_cer_pct
        b:/zh_speaker_similarity_sim_o/*/open_weights
        f:/zh_speaker_similarity_sim_o/*/sim_o
        f:/zh_speaker_similarity_sim_o/*/test_zh_cer_pct
    """,
    34: """
        f:/alarm_threshold_nats
        f:/vowel_gop_scores/*/gop_sf_nats
        f:/vowel_gop_scores/*/gop_fa_nats
    """,
    35: """
        f:/diag_sim_mean
        f:/hard_neg_grad_peak_tau
        f:/hard_neg_grad_peak_val
        f:/off_diag_sim_max
        f:/sample_losses/tau_0.05
        f:/sample_losses/tau_0.07
        f:/sample_losses/tau_0.20
        f:/sample_losses/tau_0.50
    """,
    36: """
        f:/mmau_mmar/*/mmar_pct
        f:/mmau_mmar/*/mmau_pct
        b:/mmau_mmar/*/open_weights
        f:/step_audio_r1_suite/gemini_2p5_pro/*
        f:/step_audio_r1_suite/gemini_3_pro/*
        f:/step_audio_r1_suite/step_audio_2/*
        f:/step_audio_r1_suite/step_audio_r1/*
    """,
    37: """
        f:/cm_prosody_audio/*/*
        f:/cm_text_only/*/*
        f:/macro_recall_audio_pct
        f:/macro_recall_text_pct
        f:/va_centers/中性/*
        f:/va_centers/喜悦/*
        f:/va_centers/悲伤/*
        f:/va_centers/愤怒/*
    """,
    38: """
        f:/acc_mgrd_pct/*
        f:/acc_short_cot_pct/*
        f:/acc_stt_pct/*
        f:/audio_attn_share_pct/t_0/att
        f:/audio_attn_share_pct/t_0/stt
        f:/audio_attn_share_pct/t_100/att
        f:/audio_attn_share_pct/t_100/stt
        f:/audio_attn_share_pct/t_302/att
        f:/audio_attn_share_pct/t_302/stt
        f:/audio_attn_share_pct/t_600/att
        f:/audio_attn_share_pct/t_600/stt
        f:/think_token_budgets/*
    """,
    39: """
        i:/layers/*
        f:/p_acoustic/*
        f:/p_phonetic/*
        f:/p_semantic/*
        f:/sae_operating_point/alpha
        f:/sae_operating_point/clean_delta_wer_pp
        f:/sae_operating_point/halluc_drop_pct
        f:/sae_operating_point/halluc_remaining_pct
    """,
    40: """
        f:/best_single_cfg_utility
        f:/optimal_dual_cfg/utility
        f:/optimal_dual_cfg/w_t
        f:/optimal_dual_cfg/w_v
        f:/v_00/*
        f:/v_dual/*
        f:/v_single/*
    """,
    41: """
        f:/curved_4step_drift_l2
        f:/curved_4step_euler_endpoint/*
        f:/ksteps_to_fad_2p5_plain
        f:/ksteps_to_fad_2p5_repa
        f:/ot_4step_endpoint/*
        f:/repa_speedup_x
        f:/x0/*
        f:/x1/*
    """,
    42: """
        f:/coherence_at_60s_120s_240s/ar_sliding/*
        f:/coherence_at_60s_120s_240s/dit_timing/*
        f:/coherence_at_60s_120s_240s/hybrid/*
        f:/ssm_chorus_c1_c2_mean_cosine
    """,
    43: """
        f:/itu_bt1359_window_ms/*
        f:/joint_av_in_window_mass_pct
        f:/posthoc_v2a_in_window_mass_pct
        f:/xcorr_peak_drift_ms
        f:/xcorr_peak_sync_ms
    """,
    44: """
        f:/best_of_k/k8_gain_over_k1_db
        i:/best_of_k/ks/*
        f:/best_of_k/mean_db/*
        f:/best_of_k/p10_db/*
        f:/best_of_k/p90_db/*
        f:/separation_methods/*/human_ovr
        f:/separation_methods/*/saj_overall
    """,
    45: """
        f:/median_ms
        f:/mode_ms
        i:/n_samples
        f:/pct_0_400ms
        f:/pct_overlap_lt0
    """,
    46: """
        i:/backchannel_dur_ms
        i:/bargein_yield_ms
        i:/eot_confirm_ms
        i:/hesitation_wait_ms
    """,
    47: """
        f:/example_tau_end_ms
        f:/prosody_auc
        f:/semantic_eot_auc
        f:/vad_400ms_false_cutoff_pct
        f:/vad_auc
    """,
    48: """
        f:/personaplex_smooth_lat_ms
        f:/personaplex_smooth_tor
        f:/voice_sim_600s_fifo
        f:/voice_sim_600s_pinned
    """,
    49: """
        f:/pareto_points/*/*
    """,
    50: """
        f:/cascade_p50_ms
        f:/cascade_p95_ms
        f:/cascade_p99_ms
        f:/native_s2s_p50_ms
        f:/native_s2s_p99_ms
        f:/opt_cascade_p50_ms
    """,
    51: """
        f:/dred_pesq_at_10pct_loss
        f:/msbc_fricative_retention_pct
        f:/pstn_fricative_retention_pct
        f:/zero_pesq_at_10pct_loss
    """,
    52: """
        f:/gemini_uncompressed/*
        f:/gemini_tight_10
        f:/gemini_wide_40
        f:/gemini_comp_10turn_usd_min
        f:/oai_10turn_busted_usd_min
        f:/oai_10turn_cached_usd_min
        i:/snapshot_reference/active_split_pct/agent
        i:/snapshot_reference/active_split_pct/silence
        i:/snapshot_reference/active_split_pct/user
        i:/snapshot_reference/agent_chars_synthesized
        i:/snapshot_reference/barge_in_tts_waste_pct
        f:/snapshot_reference/duration_min
        i:/snapshot_reference/system_prompt_text_tokens
        i:/snapshot_reference/turns
    """,
    53: """
        i:/breakeven_budget_min_mo
        i:/breakeven_flagship_min_mo
        i:/breakeven_standard_min_mo
        f:/fte_usd_per_month
    """,
    54: """
        i:/stages/*/clips
        f:/stages/*/clip_survival
        f:/stages/*/hours
        f:/stages/*/hour_survival
        f:/stages/*/clean_precision
        f:/stages/*/noise_contamination
        f:/stages/*/mean_dnsmos
        f:/stages/*/mean_snr_db
        f:/stages/*/mean_wer
        i:/sweep/*/clips
        f:/sweep/*/dnsmos_threshold
        f:/sweep/*/hour_retention_ratio
        f:/sweep/*/final_clean_precision
        f:/sweep/*/final_noise_contamination
        f:/sweep/*/final_mean_dnsmos
        f:/dnsmos_3p0_purity_pct
        f:/dnsmos_4p0_survival_pct
        f:/final_survival_pct
        f:/noise_contamination_drop/*
    """,
    55: """
        f:/optimal_rho_txt
        f:/peak_harmonic_pct
        f:/rare_oversample_T3
    """,
    56: """
        f:/collapse_p95_G8_pct
        f:/guarded_final_mos
        f:/guarded_final_wer_pct
        f:/hacked_final_mos
    """,
    57: """
        f:/diffro_soft_var_T0p1
        f:/diffro_soft_var_T1p0
        f:/diffro_soft_var_T4p0
        f:/diffro_st_var_T1p0
        f:/reinforce_baseline_var
        f:/soft_var_red_T1p0_x
        f:/st_var_red_T1p0_x
    """,
    58: """
        f:/base_tor_pct
        f:/duplexpo_reasoning_pct
        f:/duplexpo_tor_pct
        f:/global_rl_reasoning_pct
        f:/global_rl_tor_pct
    """,
    59: """
        i:/cmax_10min_12p5hz_fp8
        i:/cmax_10min_50hz_fp16
        f:/h100_fp16_ridge_ai
    """,
    60: """
        f:/p99_speedup_vs_sglang
        f:/sglang_90slo_qps
        f:/sglang_99slo_qps
        f:/voxserve_90slo_qps
        f:/voxserve_99slo_qps
    """,
    61: """
        f:/llm_6bit_chrf_delta
        f:/llm_6bit_ser_delta_pp
        i:/toy_samples
        f:/toy_si_sdr_db/*
        f:/tmimi_fp32_pesq
        f:/tmimi_full4bit_pesq
        f:/tmimi_mixed_pesq
        f:/tmimi_s22_chunk_ms
    """,
    62: """
        i:/nfe_grid/*
        f:/rtf_grid/*
        f:/rtfx_grid/*
    """,
    63: """
        f:/audiotetris_75pct_acc
        f:/naive_early_exit_peak_drift
        f:/spark_compute_saving_pct
        f:/spark_drift_reduction_x
        f:/spark_peak_drift
    """,
    64: """
        f:/edge_systems/*/ram_gib
        f:/edge_systems/*/ttfa_ms
        i:/llamacpp_kv_high_low/*
    """,
    65: """
        f:/e13_02_wer_pct/basic
        f:/e13_02_wer_pct/raw
        f:/e13_02_wer_pct/unilateral_mismatch
        f:/e13_02_wer_pct/whisper_bilateral
        i:/edit_counts/equiv/unsafe_regex/*
        i:/edit_counts/equiv/cer/*
        i:/edit_counts/equiv/mer/*
        i:/edit_counts/one_word/unsafe_regex/*
        i:/edit_counts/one_word/cer/*
        i:/edit_counts/one_word/mer/*
        f:/e13_03_cs_1word_pct/unsafe_regex
        f:/e13_03_cs_1word_pct/cer
        f:/e13_03_cs_1word_pct/mer
        f:/e13_03_cs_equiv_pct/cer
        f:/e13_03_cs_equiv_pct/mer
        f:/e13_03_cs_equiv_pct/unsafe_regex
    """,
    66: """
        f:/cross_panel_mos_drift
        f:/sim_o_codecA
        f:/sim_o_codecB
        f:/sim_r_codecA
        f:/sim_r_codecB
    """,
    67: """
        i:/asr_count
        f:/asr_pairs/*/macro_wer_pct
        f:/asr_pairs/*/rtfx
        i:/codec_count
        i:/tts_count
        i:/understanding_count
    """,
    68: """
        i:/blocked_repos
        i:/non_commercial_research
        i:/strong_copyleft
        i:/closed_api_metadata_only
        i:/default_fetch
        i:/clean_pass_repos
        i:/conditional_warn_repos
        i:/total_repos_audited
    """,
    69: """
        f:/mvdr_sdr_db
        f:/nonlin_absdr_db
        f:/nonlin_sdr_db
        f:/oa_best_alpha
        f:/oa_best_wer_pct
        f:/pure_se_wer_pct
        f:/raw_sdr_db
    """,
    70: """
        f:/mono_fisher_info
        f:/psi_empirical_pts/0deg
        f:/psi_empirical_pts/20deg
        f:/psi_empirical_pts/45deg
        f:/psi_empirical_pts/60deg
        f:/psi_empirical_pts/90deg
        f:/psi_theory_90deg
    """,
    71: """
        i:/notches_12ms
        i:/notches_1ms
        i:/notches_2ms
        i:/notches_5ms
        f:/peak_to_notch_db_g085
    """,
    72: """
        f:/lambda_cl_sigma035
        f:/rms_120_no_noise
        f:/rms_120_sigma035
        f:/sigma_min_exact
    """,
    73: """
        f:/confidence_acc_steps/1
        f:/confidence_acc_steps/16
        f:/confidence_acc_steps/2
        f:/confidence_acc_steps/4
        f:/confidence_acc_steps/8
        f:/s8_neg_entropy_acc
        f:/s8_random_acc
    """,
    74: """
        f:/block_vs_full_ttfa_10s_x
        f:/vrpo_jensen_reduction_x
        f:/vrpo_variance_reduction_x
    """,
    75: """
        f:/ambient_raw_vs_cadv_pct/*
        f:/pgd_broad_eps024_pct
        f:/pgd_eps024_undefended_vs_defended_pct/*
        f:/voicejailbreak_base_to_narrative_pct/*
    """,
    76: """
        i:/fsm_recovered_frames
        f:/in_domain_seg_f1_pct
        f:/ood_ece_after_platt
        f:/ood_ece_before_platt
        f:/ood_sal_fsm_seg_f1_pct
        f:/ood_shortcut_seg_f1_pct
    """,
    77: """
        f:/hash_z_at_2steps
        f:/latent_codec_ber_pct
        f:/latent_post_rvq_cap_bps
        f:/redwing_z_at_2steps
        f:/wave_post_rvq_cap_bps
        f:/waveform_codec_ber_pct
    """,
    78: """
        i:/ebu_r37_window_ms/*
        i:/itu_window_ms/*
        f:/lag_trap_lse_c
        f:/lag_trap_lse_d
        f:/lag_trap_offset_ms
        f:/random_lse_c
        f:/random_lse_d
    """,
    79: """
        f:/asr_wait_dist_at_0p35ms_cm
        f:/chunk_avg_dist_at_0p35ms_cm
        f:/saved_distance_cm_at_0p35ms
        f:/voiceguard_dist_at_0p35ms_cm
        f:/voiceguard_v_max_safe_mps
    """,
    80: """
        f:/lal_margin_before_after/*
        f:/residual_vq_rmse_cents
        f:/residual_vq_tone_acc_pct
        f:/semantic_only_rmse_cents
        f:/semantic_only_tone_acc_pct
        f:/toneunit_rmse_cents
        f:/toneunit_tone_acc_pct
    """,
    "80b": """
        f:/audio_to_text_ratio_12p5hz/english_mono
        f:/audio_to_text_ratio_12p5hz/low_resource_yoruba
        f:/audio_to_text_ratio_12p5hz/zh_en_codeswitch
        f:/lal_margin_after
        f:/lal_margin_before
        f:/lal_margin_gain
        f:/yoruba_bpe_fertility_vs_en
    """,
    81: """
        f:/deconf_auc/balanced
        f:/deconf_auc/device_leak
        f:/deconf_auc/inverted
        f:/deconf_auc/random
        f:/naive_auc/balanced
        f:/naive_auc/device_leak
        f:/naive_auc/inverted
        f:/naive_auc/random
        f:/stutter_1500ms_cutoff_pct
        f:/stutter_600ms_theory_pct
        f:/stutter_1500ms_theory_pct
        f:/stutter_adaptive_mean_ms
        f:/stutter_600ms_cutoff_pct
        f:/stutter_adaptive_cutoff_pct
        f:/stutter_rescued_pct
    """,
    82: """
        f:/dcase_adapted_pauc
        f:/dcase_dual_mic_pauc
        f:/dcase_shift_pauc
        f:/dcase_single_mic_noise_pauc
        f:/dcase_source_pauc
        f:/ecog_batch_ms
        f:/ecog_chunk_step_ms
        f:/ecog_streaming_ms
    """,
    "82b": """
        f:/dcase_adapt_recovery
        f:/dcase_adapted_pauc
        f:/dcase_dual_mic_gain
        f:/dcase_dual_mic_pauc
        f:/dcase_shift_drop
        f:/dcase_shift_pauc
        f:/dcase_single_mic_noise_pauc
        f:/dcase_source_pauc
    """,
    83: """
        f:/fsq_4d_dead_code_pct
        i:/n_traps
        f:/rtf_safe_10s_backlog_ms
        f:/rtf_safe_slack_ms
        f:/rtf_10s_backlog_ms
        f:/wer_norm_swing_pp
    """,
    84: """
        f:/cascade_llm_var_share_pct
        f:/cascade_net_var_share_pct
        f:/cascade_p95_ms
        f:/cascade_vad_var_share_pct
        f:/duplex_net_var_share_pct
        f:/duplex_p95_ms
        f:/duplex_vad_var_share_pct
    """,
    85: """
        f:/gspo_seq_ratio_var
        f:/gspo_var_reduction_x
        f:/kl_exact
        f:/kl_k1_var
        f:/kl_k3_min_val
        f:/kl_k3_var
        f:/kl_k3_var_reduction_x
        f:/token_ratio_var
    """,
    86: """
        f:/ctmc_surv_250ms
        f:/heavy_traffic_blowup_x
        f:/md1_wq_rho08_ms
        f:/mm1_wq_rho08_ms
        f:/sim_p99_rho094_ms
    """,
    87: """
        f:/kkt_loss_reduction_x
        f:/kkt_optimal_bits/*
        f:/kurtosis_gauss
        f:/kurtosis_heavy
        f:/sqnr_gauss_2to8_db/*
        f:/sqnr_heavy_2to8_db/*
        f:/sqnr_drop_2to8_db/*
        f:/sqnr_4bit_drop_db
        f:/sqnr_4bit_gauss_db
        f:/sqnr_4bit_heavy_db
    """,
    155: """
        f:/alpha
        f:/beta
        f:/d_opt_b_at_1e21_flops/kappa_133p33
        f:/d_opt_b_at_1e21_flops/kappa_1p00
        f:/d_opt_b_at_1e21_flops/kappa_36p67
        f:/d_opt_b_at_1e21_flops/kappa_4p58
        f:/kappa_values/mimi_8cb_12p5hz
        f:/kappa_values/rvq_8cb_50hz
        f:/kappa_values/semantic_12p5hz
        f:/kappa_values/text
        f:/loss_at_1e21_flops/kappa_133p33
        f:/loss_at_1e21_flops/kappa_1p00
        f:/loss_at_1e21_flops/kappa_36p67
        f:/loss_at_1e21_flops/kappa_4p58
        f:/n_opt_b_at_1e21_flops/kappa_133p33
        f:/n_opt_b_at_1e21_flops/kappa_1p00
        f:/n_opt_b_at_1e21_flops/kappa_36p67
        f:/n_opt_b_at_1e21_flops/kappa_4p58
        f:/rvq50_dn_ratio_mult
        f:/rvq50_n_shrink_factor
    """,
    156: """
        f:/collapse_fixed_point_anchor20_pct
        f:/collapse_fixed_point_anchor50_pct
        f:/collapse_gen8_std_pct_pure_synth
        f:/collapse_gen8_var_pct_anchor20
        f:/collapse_gen8_var_pct_pure_synth
        f:/lsh_b16_r8_p_hit_at_s_star_pct
        f:/lsh_b16_r8_s_star
        f:/lsh_b32_r4_s_star
        f:/lsh_b8_r16_s_star
        f:/tail_2sigma_retention_gen8_pure_synth_pct
    """,
    157: """
        f:/dpo_margin_ratio2_e10_08
        f:/kto_e10_10_batch_loss
        f:/kto_hand_neg_loss
        f:/kto_hand_pos_loss
        f:/raw_margin_ratio2_scaled
        f:/sign_flip_length_ratio
        f:/simpo_margin_invariant
    """,
    158: """
        f:/cispo_weight_at_rho1p5
        f:/dapo_upper_clip
        i:/dr_grpo_fixed_lmax
        f:/grpo_penalty_dilution_40_to_400_x
        f:/grpo_weight_at_rho1p3
        f:/sapo_weight_at_rho1p0
        f:/sapo_weight_at_rho1p5
    """,
    159: """
        i:/hangover_tail_frames
        f:/infeasibility_gap_ms
        f:/pause_protect_min_ms
        i:/schmitt_fragments
        i:/single_threshold_fragments
        f:/sla_budget_ms
        f:/sla_max_hang_at_350ms
        f:/t_pipe_ref_ms
    """,
    160: """
        f:/bt_ci_widths_sorted/*
        f:/bt_elo_sorted/*
        b:/bt_second_vs_third_separated
        b:/bt_top_vs_second_separated
        f:/fad_at_n40
        f:/fad_inf_extrap
        f:/fad_r2_fit
        f:/fad_rank_def_n8
        f:/true_fad
        i:/votes_for_10_elo
        i:/votes_for_20_elo
    """,
    161: """
        f:/acc_n2_k1_pct
        f:/acc_n2_k4_pct
        f:/acc_n8_k1_pct
        f:/acc_n8_k4_pct
        i:/counted_100hz
        i:/counted_12p5hz
        i:/counted_3hz
        i:/counted_50hz
        f:/nyquist_min_rate_hz
    """,
    162: """
        f:/disc_halluc_pct/*
        f:/hybrid_halluc_pct/*
        f:/m5db_disc_profile/*
        f:/m5db_halluc_suppression_x
        f:/m5db_hybrid_profile/*
        f:/m5db_selm_profile/*
        f:/selm_halluc_pct/*
        f:/snr_db_grid/*
    """,
    163: """
        f:/alpha082_ignorant_eer_pct
        f:/alpha082_informed_eer_pct
        f:/alpha082_utility_pct
        f:/f1_orig_hz
        f:/f1_warped_alpha082_hz
        f:/f3_orig_hz
        f:/f3_warped_alpha082_hz
        f:/fixed_point_hz
    """,
    164: """
        f:/avatarforcing_total_ms
        f:/dual_anchor_alpha005_asymp_var
        f:/dual_anchor_alpha015_asymp_var
        f:/dual_anchor_alpha035_asymp_var
        f:/ebu_r37_limit_ms
        i:/frames_60s
        f:/open_loop_60s_rmse
        f:/open_loop_60s_var
        f:/sigma
        f:/var_reduction_alpha015_at_60s_x
    """,
}

_REPORT_NUMERIC_SCHEMAS: dict[FigureNumber, dict[str, frozenset[str]]] = {
    number: {
        path: frozenset(types)
        for line in content.splitlines()
        if line.strip()
        for types, path in [line.strip().split(":", 1)]
    }
    for number, content in _REPORT_NUMERIC_SCHEMA_TEXT.items()
}


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            f"Independent hardcoded-baseline verifier for all {EXPECTED_TOTAL_FIGURES} ZH PNGs, "
            f"{EXPECTED_TOTAL_FIGURES} EN PNGs, and {EXPECTED_REPORT_COUNT} strict per-figure JSON numerical reports."
        )
    )
    parser.add_argument(
        "--json",
        "--report",
        dest="as_json",
        action="store_true",
        help="Print structured JSON summary to stdout.",
    )
    en_group = parser.add_mutually_exclusive_group()
    en_group.add_argument(
        "--check-en",
        dest="check_en",
        action="store_true",
        default=True,
        help="Verify figures_en/ PNGs and EN translation provenance (enabled by default).",
    )
    en_group.add_argument(
        "--no-en",
        dest="check_en",
        action="store_false",
        help=f"Verify ZH figures/ and {EXPECTED_REPORT_COUNT} JSON reports only (skip figures_en/).",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=ROOT,
        help="Override repository root directory (default: auto-detected repo root).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    summary = run_portable_figure_report_checks(root=args.root, check_en=args.check_en)

    if args.as_json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0 if summary["ok"] else 1

    v = summary["verified"]
    if not summary["ok"]:
        print(
            f"=== PORTABLE FIGURE & REPORT CHECKS FAILED ({summary['error_count']} issue(s)) ===",
            file=sys.stderr,
        )
        for err in summary["errors"]:
            print(f"  [FAIL] {err}", file=sys.stderr)
        return 1

    en_part = (
        f", {v['en_figures']}/{EXPECTED_TOTAL_FIGURES} EN PNGs "
        f"({v['en_quant_figures']} quant + {v['en_concept_figures']} palette-P concept)"
        if summary["check_en"]
        else " (EN skipped)"
    )
    print(
        f"PORTABLE FIGURE & REPORT CHECKS PASSED: "
        f"{v['zh_figures']}/{EXPECTED_TOTAL_FIGURES} ZH PNGs "
        f"({v['zh_quant_figures']} quant + {v['zh_concept_figures']} palette-P concept)"
        f"{en_part}, "
        f"{v['reports']}/{EXPECTED_REPORT_COUNT} JSON reports "
        f"({v['numeric_schema_paths']} numeric schema paths, {v['report_oracles']} domain oracles), "
        f"{v['live_digests_checked']} live SHA-256 digests verified."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
