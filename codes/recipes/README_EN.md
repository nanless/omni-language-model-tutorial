# 10 Single-GPU A800 Recipes, Unified Eval CLI, and Live-Mic Demo (`codes/recipes/`)

🌐 [简体中文](README.md) ｜ **English**

**[← Back to Project Home](../../README_EN.md)** · **[40 v3 Kernels](../kernels/README_EN.md)** · **[6-Station Omni-Mini](../omni_mini/README_EN.md)** · **[5 Workshops](../../workshops/README_EN.md)** · **[8 Research Handbooks](../chapters/ch00/research_en/README.md)**

This directory contains **10 hardware-oriented engineering recipes** (`r01`–`r08`, `eval_bench.py`, and `live_mic_100loc.py`) registered in `RECIPE_REGISTRY` inside [`__init__.py`](__init__.py). Every script natively supports offline pure-CPU **`--mode dry-run`** validation using only the Python 3.10+ standard library and NumPy.

## Isolation Boundary and Hardware Dispatch Policy

1. **Zero Pollution of `workshops/`**: [`workshops/`](../../workshops/README_EN.md) guarantees that all **5 workshops and 28 smoke tests (`6+5+5+6+6`)** pass in seconds on offline CPU. Any script requiring PyTorch/CUDA, model downloads, external benchmark runners, or local microphone I/O lives strictly in this directory and never adds GPU dependencies to the root `pyproject.toml`.
2. **Fail-Closed Architecture Dispatch**: `validate_hardware_policy()` blocks unsafe precision/driver combinations before execution:
    - **`sm_80` (1× NVIDIA A800-80GB, CUDA 12.4)**: permits `BF16`, `FP32`, `TF32`, and `W4A16`/`W8A16 Marlin`; **rejects native `FP8`, `NVFP4`, and `cu130` wheels** while preserving multi-GPU DDP flags.
    - **`sm_89` (RTX 4090)**: enables native `FP8`, `BF16`, and `Marlin`.
    - **`sm_120` (RTX Pro 5000 / Blackwell)**: enables `NVFP4`, `FP8`, and `BF16`.
3. **Evaluation Red-Line Alignment**: `eval_bench.py` and the 60 CLI evaluation recipes in [`assets/eval_recipes/benchmarks_cli.json`](../../assets/eval_recipes/benchmarks_cli.json) enforce the repository's four audio evaluation red lines, eight-element reporting contract, and AR-01 counterfactual mute gate.

## Complete 10-Recipe Inventory and Dry-Run Entrypoints

| ID | Script | Default Target / Dtype | Scope & Capabilities | Pure-CPU Offline Dry-Run Command |
|---|---|---|---|---|
| `r01` | [`r01_whisper_lora_sft_a800.py`](r01_whisper_lora_sft_a800.py) | `sm_80` / `bf16` | Whisper-Large-v3-Turbo single-A800 BF16 LoRA SFT & VRAM budget | `.venv/bin/python codes/recipes/r01_whisper_lora_sft_a800.py --mode dry-run` |
| `r02` | [`r02_qwen_omni_thinker_sft_a800.py`](r02_qwen_omni_thinker_sft_a800.py) | `sm_80` / `bf16` | Qwen2.5/3-Omni Thinker `cu_seqlens` packing, `<\|audio_pad\|>` & `labels=-100` SFT | `.venv/bin/python codes/recipes/r02_qwen_omni_thinker_sft_a800.py --mode dry-run` |
| `r03` | [`r03_qwen_omni_grpo_mgrd_a800.py`](r03_qwen_omni_grpo_mgrd_a800.py) | `sm_80` / `bf16` | Thinker online RLVR / DAPO / GSPO (`4e-4`) & MGRD mute-gating (1× or DDP) | `.venv/bin/python codes/recipes/r03_qwen_omni_grpo_mgrd_a800.py --mode dry-run` |
| `r04` | [`r04_parakeet_tdt_streaming_export.py`](r04_parakeet_tdt_streaming_export.py) | `sm_80` / `fp32` | Parakeet-TDT / Cache-Aware FastConformer streaming ONNX export & latency calibration | `.venv/bin/python codes/recipes/r04_parakeet_tdt_streaming_export.py --mode dry-run` |
| `r05` | [`r05_diarizen_redimnet_pipeline.py`](r05_diarizen_redimnet_pipeline.py) | `sm_80` / `tf32` | DiariZen s80 + ReDimNet2 speaker enrollment/verification & RTTM export | `.venv/bin/python codes/recipes/r05_diarizen_redimnet_pipeline.py --mode dry-run` |
| `r06` | [`r06_vllm_omni_serving_a800.py`](r06_vllm_omni_serving_a800.py) | `sm_80` / `w4a16_marlin` | vLLM-Omni / SGLang `E->P->D` async chunked prefill & 8B GQA serving dispatch | `.venv/bin/python codes/recipes/r06_vllm_omni_serving_a800.py --mode dry-run` |
| `r07` | [`r07_sarsteer_audiosae_guard_a800.py`](r07_sarsteer_audiosae_guard_a800.py) | `sm_80` / `bf16` | AudioSAE Top-K hallucination suppression & SARSteer SVD orthogonal safety guard | `.venv/bin/python codes/recipes/r07_sarsteer_audiosae_guard_a800.py --mode dry-run` |
| `r08` | [`r08_codec_vocoder_hetero_quant.py`](r08_codec_vocoder_hetero_quant.py) | `sm_80` / `w4a16_marlin` | Neural codec & vocoder heterogeneous quantization (outlier + FP32 tail protection) | `.venv/bin/python codes/recipes/r08_codec_vocoder_hetero_quant.py --mode dry-run` |
| `eval_bench` | [`eval_bench.py`](eval_bench.py) | `sm_80` / `bf16` | Unified 60-question multi-angle audio evaluation CLI (`--list-angles`, `--list-recipes`, AR-01) | `.venv/bin/python codes/recipes/eval_bench.py --mode dry-run` |
| `live_mic_100loc` | [`live_mic_100loc.py`](live_mic_100loc.py) | `cpu` / `fp32` | Compact (`<= 120` LOC) 16 kHz live-mic chunked VAD & ring-buffer streaming demo | `.venv/bin/python codes/recipes/live_mic_100loc.py --mode dry-run` |

## Offline Regression and Fail-Closed Verification

```bash
# 1. Run all 10 recipes in CPU dry-run mode plus hardware-policy and Ch34 hardcase guards
.venv/bin/python -m unittest tests/test_recipes_dryrun.py -v

# 2. Inspect all evaluation angles and 60 CLI benchmark recipes
.venv/bin/python codes/recipes/eval_bench.py --list-angles
.venv/bin/python codes/recipes/eval_bench.py --list-recipes

# 3. Verify fail-closed rejection of native FP8 on sm_80 (expected non-zero exit)
.venv/bin/python codes/recipes/r06_vllm_omni_serving_a800.py --mode dry-run --arch sm_80 --dtype fp8_native
```
