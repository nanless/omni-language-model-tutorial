# 10 套单卡 A800 工程食谱、统一评测 CLI 与实机演示目录（`codes/recipes/`）

🌐 **简体中文** ｜ [English](README_EN.md)

**[← 返回项目主页](../../README.md)** · **[40 套 v3 独立核](../kernels/README.md)** · **[6 站 Omni-Mini](../omni_mini/README.md)** · **[5 营实战营](../../workshops/README.md)** · **[8 篇源码手册](../chapters/ch00/research/README.md)**

本目录承接需要真实 GPU 硬件、外部模型权重或本机音频设备的 **10 套工程实践脚本**（`r01`–`r08` + `eval_bench.py` + `live_mic_100loc.py`），全部登记于 [`__init__.py`](__init__.py) 的 `RECIPE_REGISTRY`，并原生支持**纯 CPU 离线 `--mode dry-run`** 干跑验收（仅依赖 Python 3.10+ 标准库与 NumPy）。

## 隔离边界与硬件分流约束

1. **绝不污染 `workshops/`**：[`workshops/`](../../workshops/README.md) 承诺全部 **5 营 28 项冒烟测试（`6+5+5+6+6`）**在零 GPU、离线纯 CPU 环境下秒级通过。凡涉及 PyTorch/CUDA、模型下载、外部评测工具或本机麦克风 I/O 的脚本一律归口本目录，不把可选依赖写入仓库根 `pyproject.toml` 核心依赖。
2. **失败关闭（Fail-Closed）硬件架构分流**：`validate_hardware_policy()` 强制拦截不兼容组合：
    - **`sm_80`（1× NVIDIA A800-80GB，CUDA 12.4）**：允许 `BF16` / `FP32` / `TF32` / `W4A16` / `W8A16 Marlin`，**硬拒绝原生 `FP8`、`NVFP4` 与 `cu130` 轮子**（保留云端多卡 DDP 扩展参数）；
    - **`sm_89`（RTX 4090）**：支持原生 `FP8` / `BF16` / `Marlin`；
    - **`sm_120`（RTX Pro 5000 / Blackwell）**：支持 `NVFP4` / `FP8` / `BF16`。
3. **评测红线一致**：`eval_bench.py` 与 60 条 CLI 评测配方（[`assets/eval_recipes/benchmarks_cli.json`](../../assets/eval_recipes/benchmarks_cli.json)）严格执行四条音频评测红线、八要素口径与 AR-01 反事实遮音门禁。

## 10 套脚本全量清单与 Dry-Run 入口

| 编号 | 脚本文件 | 默认目标硬件 / 精度 | 涵盖主题与核心能力 | 纯 CPU 离线 Dry-Run 命令 |
|---|---|---|---|---|
| `r01` | [`r01_whisper_lora_sft_a800.py`](r01_whisper_lora_sft_a800.py) | `sm_80` / `bf16` | Whisper-Large-v3-Turbo 单卡 A800 BF16 LoRA SFT 与显存预算 | `.venv/bin/python codes/recipes/r01_whisper_lora_sft_a800.py --mode dry-run` |
| `r02` | [`r02_qwen_omni_thinker_sft_a800.py`](r02_qwen_omni_thinker_sft_a800.py) | `sm_80` / `bf16` | Qwen2.5/3-Omni Thinker `cu_seqlens` Packing、`<\|audio_pad\|>` 与 `labels=-100` SFT | `.venv/bin/python codes/recipes/r02_qwen_omni_thinker_sft_a800.py --mode dry-run` |
| `r03` | [`r03_qwen_omni_grpo_mgrd_a800.py`](r03_qwen_omni_grpo_mgrd_a800.py) | `sm_80` / `bf16` | Thinker 在线 RLVR / DAPO / GSPO（`4e-4`）与 MGRD 遮音门控（单卡/多卡 DDP） | `.venv/bin/python codes/recipes/r03_qwen_omni_grpo_mgrd_a800.py --mode dry-run` |
| `r04` | [`r04_parakeet_tdt_streaming_export.py`](r04_parakeet_tdt_streaming_export.py) | `sm_80` / `fp32` | Parakeet-TDT / Cache-Aware FastConformer 流式 ONNX 导出与块延迟校准 | `.venv/bin/python codes/recipes/r04_parakeet_tdt_streaming_export.py --mode dry-run` |
| `r05` | [`r05_diarizen_redimnet_pipeline.py`](r05_diarizen_redimnet_pipeline.py) | `sm_80` / `tf32` | DiariZen s80 + ReDimNet2 声纹注册验证与 RTTM 导出流水线 | `.venv/bin/python codes/recipes/r05_diarizen_redimnet_pipeline.py --mode dry-run` |
| `r06` | [`r06_vllm_omni_serving_a800.py`](r06_vllm_omni_serving_a800.py) | `sm_80` / `w4a16_marlin` | vLLM-Omni / SGLang `E->P->D` 异步 Chunked Prefill 与 8B GQA 显存并发分流 | `.venv/bin/python codes/recipes/r06_vllm_omni_serving_a800.py --mode dry-run` |
| `r07` | [`r07_sarsteer_audiosae_guard_a800.py`](r07_sarsteer_audiosae_guard_a800.py) | `sm_80` / `bf16` | AudioSAE Top-K 幻觉抑制与 SARSteer SVD 正交安全防御挂钩 | `.venv/bin/python codes/recipes/r07_sarsteer_audiosae_guard_a800.py --mode dry-run` |
| `r08` | [`r08_codec_vocoder_hetero_quant.py`](r08_codec_vocoder_hetero_quant.py) | `sm_80` / `w4a16_marlin` | 神经 Codec 与声码器异构量化（低频离群保护 + FP32 尾层保高频擦音） | `.venv/bin/python codes/recipes/r08_codec_vocoder_hetero_quant.py --mode dry-run` |
| `eval_bench` | [`eval_bench.py`](eval_bench.py) | `sm_80` / `bf16` | 统一 60 题多视角音频评测 CLI（支持 `--list-angles`、`--list-recipes` 与 AR-01 门禁） | `.venv/bin/python codes/recipes/eval_bench.py --mode dry-run` |
| `live_mic_100loc` | [`live_mic_100loc.py`](live_mic_100loc.py) | `cpu` / `fp32` | 百行级（`≤ 120` 行）16 kHz 本机实时麦克风分块 VAD 与环形缓冲交互演示 | `.venv/bin/python codes/recipes/live_mic_100loc.py --mode dry-run` |

## 离线回归与失败关闭校验

```bash
# 1. 运行全部 10 套食谱的纯 CPU dry-run、硬件架构拦截与 Ch34 难例零虚构校验
.venv/bin/python -m unittest tests/test_recipes_dryrun.py -v

# 2. 查看 60 题多视角评测 CLI 的全部视角与配方清单
.venv/bin/python codes/recipes/eval_bench.py --list-angles
.venv/bin/python codes/recipes/eval_bench.py --list-recipes

# 3. 验证 sm_80 硬拒绝原生 FP8 与 cu130（预期返回非零退出码）
.venv/bin/python codes/recipes/r06_vllm_omni_serving_a800.py --mode dry-run --arch sm_80 --dtype fp8_native
```
