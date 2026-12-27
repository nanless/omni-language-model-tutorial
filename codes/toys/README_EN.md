# 14 Single-File (<= 120 Lines) Audible-Collapse Micro-Toys

🌐 [简体中文](README.md) ｜ **English**

This directory provides 14 zero-GPU, single-file audio collapse experiments. Each script stays strictly within **120 lines** and depends only on the Python 3.10+ standard library plus `numpy>=1.26` (no `cli_runner.py`, `matplotlib`, or `torch`), so every script still runs cleanly if copied outside the repository.

## 10-Second Quickstart

```bash
# Only NumPy is required (or run: pip install -e .)
pip install "numpy>=1.26"

# List or run micro-toys through the unified CLI
python3 scripts/omni_lab.py toy list --lang en
python3 scripts/omni_lab.py toy 02
python3 scripts/omni_lab.py toy 02 --in /path/to/your_voice.wav --out /tmp/my_toy02
python3 scripts/omni_lab.py toy 02 --student

# Or execute any standalone script directly
python3 codes/toys/toy02_rvq_metal.py --out /tmp/toy02_demo
```

By default, each micro-toy searches for bundled real master audio in the priority order below and falls back to a built-in excitation waveform when run outside the repository:

1. Explicit user input via `--in <wav>` (automatically converted to 16 kHz mono);
2. [`assets/audio/v2/hero/hero_zh_cafe_clean_3200ms.wav`](../../assets/audio/v2/hero/hero_zh_cafe_clean_3200ms.wav) (the bundled 3.20 s Audio Pack v2 Hero Clip; `toy03` prioritizes the Mandarin four-tone master `zh_four_tones.wav`);
3. Bundled real speech and cafe-noise masters under [`assets/audio/real_voice/downloaded/`](../../assets/audio/real_voice/downloaded/).

Every A/B comparison group is exported with a **shared `-18 dBFS` gain and 15 ms edge fades**, preserving true relative loudness across clips while preventing boundary clicks. Each run also prints ASCII spectral, envelope, or timeline diagnostics alongside pass/fail metrics in the terminal.

## Micro-Toy Index and Student TODO Mapping

| ID | Script | Chapter | Audible Collapse Comparison | `--student` Exercise and Stub |
|---|---|---|---|---|
| `01` | `toy01_aliasing_stft.py` | Ch 00 | Aliasing ghost tones & STFT 4 ms vs. 128 ms uncertainty smear | `E00-04` · `ch00/student/stubs.py::todo_e00_04_wola_envelope` |
| `02` | `toy02_rvq_metal.py` | Ch 03 | RVQ `Q=1` metallic buzz vs. `Q=4` clean & 160 ms hard-cut clicks | `E03-08` · `ch03/student/stubs.py::todo_e03_08_rvq_loop` |
| `03` | `toy03_tonal_collapse.py` | Ch 03 | Coarse semantic VQ flattening Mandarin four-tone $f_0$ | `E03-03` · `ch03/student/stubs.py::todo_e03_03_vq_ste_step` |
| `04` | `toy04_ctc_collapse.py` | Ch 04 | CTC greedy collapse vs. forward DP marginal & silence loop hallucination | `E04-02` · `ch05/student/stubs.py::todo_e05_02_ctc_prefix_marginal` |
| `05` | `toy05_cfg_overshoot.py` | Ch 05 / Ch 08 | OT-CFM CFG `w=1` muffled vs. `w=3` sweet spot vs. `w=8` overshoot clipping | `E08-05` · `ch08/student/stubs.py::todo_e08_05_dual_cfg` |
| `06` | `toy06_delay_desync.py` | Ch 06 | Multi-stream delay-pattern ghost desync vs. causal staircase | `E06-02` · `ch04/student/stubs.py::todo_e04_02_delay_grid_and_causality` |
| `07` | `toy07_duplex_collision.py` | Ch 09 | Stereo full-duplex: Eq. (9-5) dynamic backchannel HOLD vs. barge-in YIELD | `E09-06` · `ch11/student/stubs.py::todo_e11_06_overlap_discrimination` |
| `08` | `toy08_data_collapse.py` | Ch 11 | 8-gen finite-sample recursive synthetic model collapse vs. 50% real-data anchor | `E11-06` · `ch09/student/stubs.py::todo_e09_06_collapse_evolution` |
| `09` | `toy09_grpo_chanting.py` | Ch 13 | WER-only GRPO chanting vs. prosody + KL guard on real contrast WAVs | `E13-01` · `ch10/student/stubs.py::todo_e10_11_grpo_group_advantage` |
| `10` | `toy10_int4_vocoder_buzz.py` | Ch 14 | Vocoder outlier-channel per-tensor INT4 sibilant collapse vs. per-channel/FP32 tail | `E14-07` · `ch13/student/stubs.py::todo_e13_07_hetero_quant_sqnr` |
| `11` | `toy11_spatial_comb_se.py` | Ch 18 | Over-suppression hollow SE (Oracle noise PSD baseline) & 2 ms dual-mic comb barrel | `E18-12` · `ch15/student/stubs.py::todo_e15_12_comb_filter_metrics` |
| `12` | `toy12_watermark_wash.py` | Ch 16 | 4-stage neural codec HF watermark washout vs. blind latent dirty-paper coding | `E16-02` · `ch17/student/stubs.py::todo_e17_02_compute_snr_db` |
| `13` | `toy13_sarcasm_audio_blind.py` | Ch 07 | Paralinguistic sarcasm vs. Audio-Blind text-only shortcut (live $f_0$/pause/breathiness) | `E07-01` · `ch07/student/stubs.py::todo_e07_01_symmetric_infonce` |
| `14` | `toy14_eval_trap_norm_simr.py` | Ch 15 | Three eval traps: asymmetric norm ghost WER, >100% silence loop & SIM-r inversion | `E15-01` · `ch14/student/stubs.py::todo_e14_01_levenshtein_wer_cer` |

## Pairing with Student TODO Verification

1. Run `python3 scripts/omni_lab.py toy 06 --student` to hear the uncompensated delay-pattern collapse first and see the exact `stubs.py` path and function name printed in the terminal.
2. Implement the corresponding `todo_*` function in that stub file.
3. Run `python3 scripts/omni_lab.py check E06-02 --lang en` or `python3 scripts/omni_lab.py check --progress --lang en` to verify your fix and track overall progress across all 48 student exercises.
