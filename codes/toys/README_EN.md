# 18 Single-File (<= 120 Lines) Audible-Collapse Micro-Toys

🌐 [简体中文](README.md) ｜ **English**

**[← Back to Project Home](../../README_EN.md)** · **[40 v3 Kernels](../kernels/README_EN.md)** · **[6-Station Omni-Mini](../omni_mini/README_EN.md)** · **[5 Workshops](../../workshops/README_EN.md)** · **[38 Exercise Workbooks](../../exercises_en/README.md)**

This directory provides **18** zero-GPU, single-file audio collapse experiments (`toy01`–`toy18`). Each script stays strictly within **120 lines** and depends only on the Python 3.10+ standard library plus `numpy>=1.26` (no `cli_runner.py`, `matplotlib`, or `torch`), so every script runs cleanly even when copied outside the repository.

## 10-Second Quickstart and Fault-Injection Flags

```bash
# Only NumPy is required (or run: pip install -e .)
pip install "numpy>=1.26"

# List or run micro-toys through the unified CLI
python3 scripts/omni_lab.py toy list --lang en
python3 scripts/omni_lab.py toy 02
python3 scripts/omni_lab.py toy 02 --in /path/to/your_voice.wav --out /tmp/my_toy02
python3 scripts/omni_lab.py toy 02 --student

# Run standalone scripts directly with fault injection (--break) and self-checks (--verify)
python3 codes/toys/toy02_rvq_metal.py --out /tmp/toy02_demo
python3 codes/toys/toy02_rvq_metal.py --break rvq_q1 --out /tmp/toy02_break
python3 codes/toys/toy15_audio_zoom_and_mgrd_rl.py --break no_zoom --verify
python3 codes/toys/toy18_deltanet_rollback_and_transport.py --verify
```

All **18/18** micro-toys expose a uniform CLI contract:

- `--in <wav>`: passes a custom local audio file (automatically converted to 16 kHz mono). When omitted, each script checks [`assets/audio/v2/hero/hero_zh_cafe_clean_3200ms.wav`](../../assets/audio/v2/hero/hero_zh_cafe_clean_3200ms.wav) (`toy03` prioritizes `zh_four_tones.wav`), then [`assets/audio/real_voice/downloaded/`](../../assets/audio/real_voice/downloaded/), and finally falls back to a built-in excitation waveform when run standalone.
- `--out <dir>`: writes every A/B comparison WAV group with a **shared `-18 dBFS` gain and 15 ms edge fades**, preserving true relative loudness without clipping while printing ASCII spectral, envelope, or timeline diagnostics in the terminal.
- `--break [MODE]`: fault-injection switch. Passing `--break` alone triggers the primary failure mode; passing an explicit mode name (such as `rvq_q1`, `no_zoom`, `turn_collision`, `naive_ablation`, or `tcp_rto`) isolates a targeted collapse for side-by-side listening and metric comparison.
- `--verify`: executes built-in non-circular numerical and acoustic self-checks, returning exit code `0` on pass and non-zero on regression.
- `--student`: enables the student fill-in workflow (`toy01`–`toy14` bind to `todo_*` stubs under `codes/chapters/ch*/student/stubs.py`; `toy15`–`toy18` run standalone v3 contrastive self-checks).

## 18 Micro-Toys, v3.0 Chapters, and Exercise Mapping

The table below mirrors `micro_toys` in `scripts/book_manifest.json`, listing each script's v3.0 chapter, active textbook `book_id` (with underlying legacy stub IDs in parentheses), fault modes, and student stub hook:

| ID | Script | v3.0 Chapter | Audible Collapse Comparison | Active v3 ID (Legacy ID) & Student Stub | `--break` Modes |
|---|---|---|---|---|---|
| `01` | [`toy01_aliasing_stft.py`](toy01_aliasing_stft.py) | `Ch00b` / `Ch02` | Aliasing ghost tones & STFT 4 ms vs. 128 ms uncertainty smear | `E02-02` (`E00-04`) · `ch00/student/stubs.py::todo_e00_04_wola_envelope` | `aliasing`, `stft_128ms`, `stft_4ms` |
| `02` | [`toy02_rvq_metal.py`](toy02_rvq_metal.py) | `Ch17` | RVQ `Q=1` metallic buzz vs. `Q=4` clean & 160 ms hard-cut clicks | `E17-04` (`E03-08`) · `ch03/student/stubs.py::todo_e03_08_rvq_loop` | `rvq_q1`, `hardcut_160ms` |
| `03` | [`toy03_tonal_collapse.py`](toy03_tonal_collapse.py) | `Ch17` | Coarse semantic VQ flattening Mandarin four-tone $f_0$ | `E17-02` (`E03-03`) · `ch03/student/stubs.py::todo_e03_03_vq_ste_step` | `f0_flat` |
| `04` | [`toy04_ctc_collapse.py`](toy04_ctc_collapse.py) | `Ch06` | CTC greedy collapse vs. forward DP marginal & silence loop hallucination | `E06-02` (`E04-02` / `E05-02`) · `ch05/student/stubs.py::todo_e05_02_ctc_prefix_marginal` | `greedy_blank`, `silence_loop` |
| `05` | [`toy05_cfg_overshoot.py`](toy05_cfg_overshoot.py) | `Ch35` / `Ch36` | OT-CFM CFG `w=1` muffled vs. `w=3` sweet spot vs. `w=8` overshoot clipping | `E36-03` (`E08-05`) · `ch08/student/stubs.py::todo_e08_05_dual_cfg` | `cfg_w1`, `cfg_w8` |
| `06` | [`toy06_delay_desync.py`](toy06_delay_desync.py) | `Ch12` | Multi-stream delay-pattern ghost desync vs. causal staircase | `E12-02` (`E06-02` / `E04-02`) · `ch04/student/stubs.py::todo_e04_02_delay_grid_and_causality` | `desync`, `non_causal` |
| `07` | [`toy07_duplex_collision.py`](toy07_duplex_collision.py) | `Ch18` | Stereo full-duplex: dynamic backchannel HOLD vs. barge-in YIELD | `E18-06` (`E09-06` / `E11-06`) · `ch11/student/stubs.py::todo_e11_06_overlap_discrimination` | `naive_vad` |
| `08` | [`toy08_data_collapse.py`](toy08_data_collapse.py) | `Ch23` | 8-gen finite-sample recursive synthetic model collapse vs. 50% real-data anchor | `E23-06` (`E11-06` / `E09-06`) · `ch09/student/stubs.py::todo_e09_06_collapse_evolution` | `pure_synth` |
| `09` | [`toy09_grpo_chanting.py`](toy09_grpo_chanting.py) | `Ch25` | WER-only GRPO chanting vs. prosody + KL guard on real contrast WAVs | `E25-04` (`E13-02` / stub `E10-11`) · `ch10/student/stubs.py::todo_e10_11_grpo_group_advantage` | `wer_only` |
| `10` | [`toy10_int4_vocoder_buzz.py`](toy10_int4_vocoder_buzz.py) | `Ch22` | Vocoder outlier-channel per-tensor INT4 sibilant collapse vs. per-channel/FP32 tail | `E22-07` (`E14-07` / `E13-07`) · `ch13/student/stubs.py::todo_e13_07_hetero_quant_sqnr` | `per_tensor_int4` |
| `11` | [`toy11_spatial_comb_se.py`](toy11_spatial_comb_se.py) | `Ch37` | Over-suppression hollow SE (Oracle noise PSD baseline) & 2 ms dual-mic comb barrel | `E37-05` (`E18-12` / `E15-12`) · `ch15/student/stubs.py::todo_e15_12_comb_filter_metrics` | `over_se`, `comb_2ms` |
| `12` | [`toy12_watermark_wash.py`](toy12_watermark_wash.py) | `Ch28` | 4-stage neural codec HF watermark washout vs. blind latent dirty-paper coding | `E28-02` (`E16-08` / stub `E17-02`) · `ch17/student/stubs.py::todo_e17_02_compute_snr_db` | `hf_wash` |
| `13` | [`toy13_sarcasm_audio_blind.py`](toy13_sarcasm_audio_blind.py) | `Ch11` | Paralinguistic sarcasm vs. Audio-Blind text-only shortcut ($f_0$/pause/breathiness) | `E11-01` (`E01-11` / stub `E07-01`) · `ch07/student/stubs.py::todo_e07_01_symmetric_infonce` | `audio_blind` |
| `14` | [`toy14_eval_trap_norm_simr.py`](toy14_eval_trap_norm_simr.py) | `Ch31` | Three eval traps: asymmetric norm ghost WER, >100% silence loop & `SIM-r` inversion | `E31-01` (`E15-01` / `E14-01`) · `ch14/student/stubs.py::todo_e14_01_levenshtein_wer_cer` | `asym_norm`, `silence_loop`, `simr_inversion` |
| `15` | [`toy15_audio_zoom_and_mgrd_rl.py`](toy15_audio_zoom_and_mgrd_rl.py) | `Ch15` / `Ch26` | Audio-Zoom 12.5 Hz transient miss vs. 100 Hz resolve & MGRD counterfactual mute gate | `E26-02` (`E13-06` / `E10-16`; standalone v3 check) | `no_zoom`, `no_mgrd_gate` |
| `16` | [`toy16_tmrope_ruler_scale.py`](toy16_tmrope_ruler_scale.py) | `Ch12` | 3D TMRoPE ruler scale: 6.40 s mm-ruler vs. 112.52 h km-ruler & turn collision | `E12-10` (`vol2_v3_exercises`; standalone v3 check) | `turn_collision`, `wrong_base` |
| `17` | [`toy17_audiosae_sarsteer_defense.py`](toy17_audiosae_sarsteer_defense.py) | `Ch16` / `Ch27` | AudioSAE residual-preserving suppression & SARSteer orthogonal safety defense | `E16-03` (`E07-16`; standalone v3 check) | `naive_ablation`, `l1_shrink` |
| `18` | [`toy18_deltanet_rollback_and_transport.py`](toy18_deltanet_rollback_and_transport.py) | `Ch12` / `Ch18` / `Ch22` | Gated DeltaNet 8-snapshot barge-in rollback (96 MiB/stream) & WebRTC vs. TCP 600 ms blackhole | `E12-08` (`E06-16` / `E04-16`; standalone v3 check) | `no_snapshot`, `tcp_rto` |

## Pairing with Student Fill-In Verification

1. Run `python3 scripts/omni_lab.py toy 06 --student` to hear the uncompensated delay-pattern collapse first and see the exact `stubs.py` path and function name printed in the terminal.
2. Implement the corresponding `todo_*` function in that stub file.
3. Run `python3 scripts/omni_lab.py check E12-02 --lang en` or `python3 scripts/omni_lab.py check --progress --lang en` to verify your fix and track overall progress across all 48 student exercises.
4. Run `python3 scripts/omni_lab.py toy 15 --verify` (through `toy 18`) to verify the v3 thematic fault-injection and recovery checks.
