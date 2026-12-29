# 40 Standalone Pure-NumPy v3 Kernels and 6 Fast Exercise Packages (`codes/kernels/`)

🌐 [简体中文](README.md) ｜ **English**

**[← Back to Project Home](../../README_EN.md)** · **[23 Compatible Packages](../chapters/README_EN.md)** · **[6-Station Omni-Mini](../omni_mini/README_EN.md)** · **[18 Micro-Toys](../toys/README_EN.md)** · **[38 Exercise Workbooks](../../exercises_en/README.md)**

This directory hosts the **40 standalone pure-NumPy v3.0 teaching kernels (`g01`–`g40`)** and **6 fast volume exercise packages (`vol1..6_v3_exercises.py`, 164 new exercises)**. It is completely isolated from the 23 zero-modification backward-compatible packages under [`codes/chapters/`](../chapters/README_EN.md) and demonstrates fine-grained mathematical mechanisms across Volumes 1–6.

## Isolation Boundary and Engineering Contracts

1. **Zero Modification to Legacy Packages**: Nothing here mutates the 23 physical packages (58 `core/*.py` modules) under [`codes/chapters/`](../chapters/README_EN.md) or rewrites their regression baselines.
2. **Fast Offline CPU Execution**: All kernels and extension exercises adhere to the root `pyproject.toml` core dependency contract (Python `>=3.10` + `numpy>=1.26`), running deterministically offline without GPU hardware.
3. **Non-Circular Dual Verification**: Every exercise and kernel is checked against independent closed-form mathematics or exact invariants rather than outputs captured from the code under test:
    - [`scripts/exercise_numeric_checks_v3.py`](../../scripts/exercise_numeric_checks_v3.py): covers all 164 `V3-EXX-YY` exercises with **926 independent numeric checks**.
    - [`scripts/exercise_transfer_checks_v3.py`](../../scripts/exercise_transfer_checks_v3.py): sweeps non-default parameter regimes across all **40 kernel groups (`G01`–`G40`) with 155 transfer probes** to rule out hardcoded shortcuts.

## 40 Standalone v3 Teaching Kernels by Volume (`g01`–`g40`)

### Volume 1 · Perception, Front-Ends, SSL, ASR, and Multi-Speaker (`G01`–`G17`, 17 kernels)

| ID | Module | Chapter | Core Mechanism & Falsifiable Diagnostics |
|---|---|---|---|
| `G01` | [`g01_stft_cola_ola.py`](g01_stft_cola_ola.py) | `Ch02` | STFT/ISTFT and periodic vs. symmetric squared-Hann COLA diagnostics |
| `G02` | [`g02_mel_filterbank_diag.py`](g02_mel_filterbank_diag.py) | `Ch02` | 128-Mel HTK vs. Slaney filterbank dead-band and equal-area tilt diagnostics |
| `G03` | [`g03_sro_clock_drift.py`](g03_sro_clock_drift.py) | `Ch02` | Dual-crystal Sampling Rate Offset (SRO) drift and linear ASRC compensation |
| `G04` | [`g04_pitch_yin_cmndf.py`](g04_pitch_yin_cmndf.py) | `Ch02` | YIN pitch ($f_0$) estimation and CMNDF valley search |
| `G05` | [`g05_cepstrum_lpc_mfcc.py`](g05_cepstrum_lpc_mfcc.py) | `Ch02` | Real cepstrum, Levinson-Durbin LPC, and orthonormal DCT-II MFCC |
| `G06` | [`g06_spectral_wiener_se.py`](g06_spectral_wiener_se.py) | `Ch03` | Spectral subtraction, Wiener filtering, and oversubtraction musical-noise diagnostics |
| `G07` | [`g07_vad_schmitt_fsm.py`](g07_vad_schmitt_fsm.py) | `Ch03` | Four-state Schmitt-trigger hysteresis VAD state machine |
| `G08` | [`g08_cache_aware_chunk_attn.py`](g08_cache_aware_chunk_attn.py) | `Ch04` | Cache-Aware FastConformer chunk-causal mask and dual ring-buffer recursion |
| `G09` | [`g09_ctc_forward_backward.py`](g09_ctc_forward_backward.py) | `Ch06` | CTC collapse operator, log-domain forward-backward, posteriors, and analytic gradient |
| `G10` | [`g10_ctc_prefix_beam.py`](g10_ctc_prefix_beam.py) | `Ch06` | CTC prefix beam search with `(p_blank, p_non_blank)` tracking and optional external LM |
| `G11` | [`g11_shallow_fusion_ilme.py`](g11_shallow_fusion_ilme.py) | `Ch06` | External LM shallow fusion and Internal Language Model Estimation (ILME) |
| `G12` | [`g12_pruned_rnnt_tdt.py`](g12_pruned_rnnt_tdt.py) | `Ch06` | RNN-T lattice flow conservation, pruned band (`S=5`), and TDT skip decoding |
| `G13` | [`g13_whisper_seek_window.py`](g13_whisper_seek_window.py) | `Ch07` | Whisper 30 s sliding window, seek state machine, and three-gate temperature fallback |
| `G14` | [`g14_tcpgen_trie_bias.py`](g14_tcpgen_trie_bias.py) | `Ch08` | TCPGen prefix trie pointer network and `<OOB>` escape-gate probability conservation |
| `G15` | [`g15_ctc_viterbi_forced_align.py`](g15_ctc_viterbi_forced_align.py) | `Ch08` | Plain DTW vs. blank-constrained CTC Viterbi forced alignment |
| `G16` | [`g16_speaker_aam_asnorm_eer.py`](g16_speaker_aam_asnorm_eer.py) | `Ch09` | Speaker verification: AAM-Softmax (ArcFace), AS-Norm, and EER / `minDCF` scan |
| `G17` | [`g17_powerset_diar_cpwer_der.py`](g17_powerset_diar_cpwer_der.py) | `Ch09` | Powerset diarization decoding, `cpWER`/`tcpWER`, and DER decomposition |

### Volume 2 · Omni Thinker Backbones, Acoustic Reasoning, and Interpretability (`G18`–`G23`, 6 kernels)

| ID | Module | Chapter | Core Mechanism & Falsifiable Diagnostics |
|---|---|---|---|
| `G18` | [`g18_bbpe_vocab_offset.py`](g18_bbpe_vocab_offset.py) | `Ch12` | Byte-level BPE (BBPE) multimodal vocabulary offset and domain-masked softmax |
| `G19` | [`g19_tmrope_3d_interleaved.py`](g19_tmrope_3d_interleaved.py) | `Ch12` | Interleaved 3D TMRoPE with physical wall-clock wavelength anchoring |
| `G20` | [`g20_moe_modality_balance.py`](g20_moe_modality_balance.py) | `Ch12` | Sparse MoE modality-specific routing and per-modality load-balance loss |
| `G21` | [`g21_gated_deltanet_wy.py`](g21_gated_deltanet_wy.py) | `Ch12` | Gated DeltaNet targeted erase-write recurrence and exact WY chunkwise parallel form |
| `G22` | [`g22_rope_decay_reinject.py`](g22_rope_decay_reinject.py) | `Ch15` | Symmetric RoPE long-CoT dilution, reinjection, and 12.5→100 Hz `crop_and_zoom` |
| `G23` | [`g23_audiosae_sarsteer_svd.py`](g23_audiosae_sarsteer_svd.py) | `Ch16` | AudioSAE sparse encoders (L1 / Top-K / JumpReLU) and SARSteer SVD orthogonal projection |

### Volume 3 · Streaming Output, Full-Duplex, Voice Agents, and Serving (`G24`–`G32`, 9 kernels)

| ID | Module | Chapter | Core Mechanism & Falsifiable Diagnostics |
|---|---|---|---|
| `G24` | [`g24_vq_ste_ema_fsq.py`](g24_vq_ste_ema_fsq.py) | `Ch17` | VQ-STE, EMA dead-code revival, multi-stage RVQ, and FSQ mixed-radix bijection |
| `G25` | [`g25_griffin_lim_phase.py`](g25_griffin_lim_phase.py) | `Ch17` | Griffin-Lim and Fast Griffin-Lim phase reconstruction |
| `G26` | [`g26_pbfdaf_aec_dtd.py`](g26_pbfdaf_aec_dtd.py) | `Ch18` | WebRTC AEC3 Partitioned Block Frequency-Domain Adaptive Filter (PBFDAF) & DTD |
| `G27` | [`g27_vap_turn_projection.py`](g27_vap_turn_projection.py) | `Ch18` | Voice Activity Projection (VAP) 256-state future activity and turn-shift marginalization |
| `G28` | [`g28_moshi_dual_stream_step.py`](g28_moshi_dual_stream_step.py) | `Ch19` | Moshi 80 ms 17-stream orthogonal embedding addition and $\Delta_a$ delay step |
| `G29` | [`g29_xgrammar_fsm_mask.py`](g29_xgrammar_fsm_mask.py) | `Ch21` | xgrammar offline-CI / online-CD dual-set FSM constrained decoding masks |
| `G30` | [`g30_flash_online_softmax.py`](g30_flash_online_softmax.py) | `Ch22` | FlashAttention safe online softmax blockwise recurrence |
| `G31` | [`g31_paged_prefix_async_prefill.py`](g31_paged_prefix_async_prefill.py) | `Ch22` | Content-hashed prefix caching, PagedAttention page-table pool, and async chunked prefill |
| `G32` | [`g32_speculative_exact_sample.py`](g32_speculative_exact_sample.py) | `Ch22` | Speculative decoding / Multi-Token Prediction (MTP) exact distribution sampling |

### Volumes 4–6 · Training, Online RL, Safety, Evaluation, and Electives (`G33`–`G40`, 8 kernels)

| ID | Module | Volume & Chapter | Core Mechanism & Falsifiable Diagnostics |
|---|---|---|---|
| `G33` | [`g33_varlen_packing_tmrope_reset.py`](g33_varlen_packing_tmrope_reset.py) | `Vol.4 · Ch23` | Multimodal varlen packing `cu_seqlens` mask and 3D TMRoPE reset |
| `G34` | [`g34_lora_molora_routing.py`](g34_lora_molora_routing.py) | `Vol.4 · Ch24` | LoRA / MoLoRA routing, `labels=-100` gradient isolation, and offline preference losses |
| `G35` | [`g35_six_rlvr_kl_k3.py`](g35_six_rlvr_kl_k3.py) | `Vol.4 · Ch25` | Six critic-free RLVR optimizers (GRPO/DAPO/Dr.GRPO/GSPO/CISPO/SAPO) and KL $k_3$ direction |
| `G36` | [`g36_mgrd_duplexpo_counterfactual.py`](g36_mgrd_duplexpo_counterfactual.py) | `Vol.4 · Ch26` | MGRD counterfactual audio-blind dual-gate, ATAR, and DuplexPO critical-window mask |
| `G37` | [`g37_min_tdcf_mcadams_watermark.py`](g37_min_tdcf_mcadams_watermark.py) | `Vol.4 · Ch28` | ASVspoof 5 `minDCF`/`min-tDCF`, $C_{\mathrm{llr}}$, latent watermark BER, and McAdams warp |
| `G38` | [`g38_sisdr_stoi_lufs_blind.py`](g38_sisdr_stoi_lufs_blind.py) | `Vol.5 · Ch31` | Scale-invariant SI-SDR, short-time STOI, ITU-R BS.1770 gated LUFS, and AR-01 mute gate |
| `G39` | [`g39_otcfm_bimodal_euler_heun.py`](g39_otcfm_bimodal_euler_heun.py) | `Vol.6 · Ch35` | 1D bimodal `+8/-8` OT-CFM analytic velocity, Euler vs. Heun ODE, Sway Sampling, and Dual-CFG |
| `G40` | [`g40_gcc_phat_mvdr_foa.py`](g40_gcc_phat_mvdr_foa.py) | `Vol.6 · Ch37` | GCC-PHAT sign convention (`k_lag`), 2-mic half-wavelength MVDR, and FOA $\mathrm{SO}(3)$ rotation |

## Six Fast v3 Exercise Packages (164 Exercises) and Non-Circular Oracles

[`exercises/`](exercises/) provides 6 isolated pure-NumPy exercise suites totaling 164 `V3-EXX-YY` exercises (combined with the 256 active legacy-mapped exercises in `codes/chapters/`, the textbook registers 420 active CLI exercises):

| Extension Package | Chapters | Exercises | CLI Entrypoint |
|---|---|---:|---|
| [`exercises/vol1_v3_exercises.py`](exercises/vol1_v3_exercises.py) | `Vol.1` (`Ch02`–`Ch09`) | 41 | `.venv/bin/python -m codes.kernels.exercises.vol1_v3_exercises --list --lang en` |
| [`exercises/vol2_v3_exercises.py`](exercises/vol2_v3_exercises.py) | `Vol.2` (`Ch10`–`Ch16`) | 38 | `.venv/bin/python -m codes.kernels.exercises.vol2_v3_exercises --list --lang en` |
| [`exercises/vol3_v3_exercises.py`](exercises/vol3_v3_exercises.py) | `Vol.3` (`Ch17`–`Ch22`) | 14 | `.venv/bin/python -m codes.kernels.exercises.vol3_v3_exercises --list --lang en` |
| [`exercises/vol4_v3_exercises.py`](exercises/vol4_v3_exercises.py) | `Vol.4` (`Ch23`–`Ch28`) | 25 | `.venv/bin/python -m codes.kernels.exercises.vol4_v3_exercises --list --lang en` |
| [`exercises/vol5_v3_exercises.py`](exercises/vol5_v3_exercises.py) | `Vol.5` (`Ch29`–`Ch34`) | 42 | `.venv/bin/python -m codes.kernels.exercises.vol5_v3_exercises --list --lang en` |
| [`exercises/vol6_v3_exercises.py`](exercises/vol6_v3_exercises.py) | `Vol.6` (`Ch35`, `Ch37`) | 4 | `.venv/bin/python -m codes.kernels.exercises.vol6_v3_exercises --list --lang en` |

```bash
# Run all 926 non-circular numeric assertions and 155 kernel transfer probes
.venv/bin/python scripts/exercise_numeric_checks_v3.py --check
.venv/bin/python scripts/exercise_transfer_checks_v3.py --check

# Execute the 40-kernel and v3-exercise unit test suites
.venv/bin/python -m unittest tests/test_kernels_g01_g08.py tests/test_kernels_g09_g16.py tests/test_kernels_g17_g24.py tests/test_kernels_g25_g32.py tests/test_kernels_g33_g40.py tests/test_v3_exercises.py -v
```
