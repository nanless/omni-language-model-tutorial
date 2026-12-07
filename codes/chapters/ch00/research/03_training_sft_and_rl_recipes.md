# 手册 03 · 预训练、多模态 SFT 与音频 RL 源码实录（HB-03）

🌐 **简体中文** ｜ [English](../research_en/03_training_sft_and_rl_recipes.md)

> **手册定位**：本手册对应正文第 11 章与附录 C `§21.1`，系统整理多卡 GPU 隔离训练环境、本地 `ms-swift-fork` 源码审计、DeepSpeed ZeRO-3 语音输出陷阱机理、`verl-omni` 分布式强化学习、`Lhotse`/`Emilia-Pipe` 数据管线，以及五大开源语音训练框架的工程选型对照。
> **证据徽章**：本页按 [`README.md`](README.md) 约定标注 **`[A-一手源码核验]`**、**`[B-官方文档与论文]`** 与 **`[C-隔离环境复现配方]`**；全部上游仓库 URL 与四层许可均与 [`SOURCES.lock.json`](../SOURCES.lock.json) 对齐。

---

## 1. 隔离 GPU 训练环境与硬件显存基线（`[C-隔离环境复现配方]`）

教程根目录的 `.venv` 仅锁定 6 个零 GPU 轻量依赖，用于保障全书 331 道纯 NumPy 练习与离线 PDF 构建的跨平台确定性。复现 PyTorch、DeepSpeed、Megatron-Core 或 `verl-omni` 多卡训练配方时，请按训练框架在仓库外创建独立虚拟环境，避免反向污染主 `.venv`。

```bash
# 环境 A：ms-swift 音频/全模态 SFT 与 GRPO/GSPO（PyTorch + DeepSpeed + vLLM）
python3 -m venv ~/venvs/omni-train-swift
source ~/venvs/omni-train-swift/bin/activate
pip install --upgrade pip
pip install "torch>=2.5" "torchaudio>=2.5" "transformers>=4.50" "deepspeed>=0.15"
pip install "qwen-omni-utils>=0.0.9" "soundfile" "decord" "trl" "math_verify"
pip install "git+https://github.com/modelscope/ms-swift.git"

# 环境 B：verl + verl-omni 分布式多卡强化学习（FSDP/Megatron + vllm-omni Rollout）
python3 -m venv ~/venvs/omni-rl-verl
source ~/venvs/omni-rl-verl/bin/activate
pip install --upgrade pip
pip install "ray[default]" "vllm" "vllm-omni" "verl" "soundfile" "librosa"
# 安装 verl-omni 扩展并声明 VERL_USE_EXTERNAL_MODULES=verl_omni
git clone https://github.com/verl-project/verl-omni.git ~/src/verl-omni
pip install -e ~/src/verl-omni --no-deps
```

全模态训练的显存开销由主干权重、优化器状态、变长音频序列激活与可选的 Talker/Rollout 引擎共同决定。下表汇总本手册全部典型配方的实测卡数与单卡显存基线，便于在启动作业前核对集群预算：

| 训练任务与模型 | 框架与并行策略 | 精度与关键特性 | 实测卡数 × 单卡显存 | 核心显存瓶颈 |
| :--- | :--- | :--- | :---: | :--- |
| **Qwen2-Audio-7B 单卡 LoRA** | `ms-swift` 单卡 `swift sft` | BF16，冻结音频塔与对齐器，`r=8` | 1×24～48 GiB | 变长梅尔激活与 `max_length=2048` |
| **Qwen2.5-Omni-7B 四模态 SFT** | `ms-swift` + DeepSpeed ZeRO-2 | BF16，LoRA `all-linear`，`ENABLE_AUDIO_OUTPUT=1` | 4×35 GiB | 音视频混合批激活与未卸载 Talker |
| **Qwen3-Omni-30B-A3B Transformers SFT** | `ms-swift` + FlashAttention 打包 | BF16，LoRA，`--packing true` | 2×48 GiB | 30.5B MoE 全权重驻留与专家激活 |
| **Qwen3-Omni-30B-A3B ZeRO-3 SFT** | `ms-swift` + DeepSpeed ZeRO-3 | BF16，`--experts_impl grouped_mm --padding_free true` | 2×60 GiB | ZeRO-3 跨卡参数收集与批大小 8 |
| **Qwen3-Omni-30B-A3B Megatron MoE** | `ms-swift` `megatron sft`（`EP=2`） | BF16，`ENABLE_AUDIO_OUTPUT=0`，SP + 全重计算 | 2×50 GiB | 专家并行 All-to-All 通信与打包长度 |
| **Qwen2.5-Omni-7B 多模态 GRPO** | `ms-swift` `swift rlhf` + ZeRO-2 | BF16，LoRA，`G=8`，`max_length=8192` | 4×50 GiB | 8 路长回复采样激活与策略比率缓存 |
| **GSPO 序列级全参数 RLVR** | `ms-swift` / `verl-omni` + vLLM | BF16，colocate vLLM，`sleep_level=1`，`G=16` | 8×80 GiB | 16 路 8k 思维链 Rollout 与 KV 显存 |

---

## 2. `ms-swift-fork` 一手源码审计与训练配方（`[A-一手源码核验]`）

本节所有源码路径、类名、环境变量与 CLI 参数均逐行核验自本地 `ms-swift-fork` 仓库。该框架将音频与全模态模型统一注册在 `swift/model/models/` 与 `swift/template/templates/` 两层抽象中，使同一套 `swift sft`、`megatron sft` 与 `swift rlhf` 命令行能够直接驱动多代音频及全模态主干。

### 2.1 11 个音频与全模态模型家族注册表（`[A-一手源码核验]`）

直接核查 `swift/model/models/` 与对应模板定义，本地 `ms-swift-fork` 原生支持 11 个音频与全模态模型家族，覆盖纯音频理解、流式 ASR、端到端全模态 Thinker–Talker 与全双工端侧架构：

| 序号 | 注册类型标识 | 源码定义文件 | 核心加载器 / 模板类 | 支持模态与典型检查点 | 关键依赖与训练注意事项 |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 1 | `qwen_audio` | `swift/model/models/qwen.py` | `QwenAudioLoader` | 音频 + 文本（Qwen-Audio） | 早期 Whisper 编码器接口，固定 30 s 窗 |
| 2 | `qwen2_audio` | `swift/model/models/qwen.py` | `Qwen2AudioLoader` | 音频 + 文本（Qwen2-Audio-7B） | 示例脚本要求匹配 `transformers==4.48.*` |
| 3 | `qwen2_5_omni` | `swift/model/models/qwen.py` | `Qwen2_5OmniLoader` / `Qwen2_5OmniTemplate` | 文本 + 图像 + 音频 + 视频（3B / 7B） | 须装 `qwen_omni_utils`、`decord`；3B 权重非商用 |
| 4 | `qwen3_omni_moe` | `swift/model/models/qwen.py` | `Qwen3OmniLoader` / `Qwen3OmniTemplate` | 四模态 MoE（30B-A3B Instruct/Thinking/Captioner） | 须装 `qwen_omni_utils>=0.0.9`；自动挂接混排补丁 |
| 5 | `qwen3_asr` | `swift/model/models/qwen.py` | `Qwen3ASR` 加载器与模板 | 多语语音转写与时间戳（0.6B / 1.7B） | AuT 12.5 Hz 编码器，Apache-2.0 全开放 |
| 6 | `minicpmo` | `swift/model/models/minicpm.py` | MiniCPM-o 系列加载器与模板 | 音视频全双工端侧（MiniCPM-o 2.6 / 4.5） | 需区分单工对话与 1 Hz 分片数据模板 |
| 7 | `step_audio` | `swift/model/models/stepfun.py` | Step-Audio 加载器与模板 | 双码本语音理解与对话（Step-Audio-Chat） | 16.7 Hz 语义与 25 Hz 声学 2:3 交错流 |
| 8 | `step_audio2_mini` | `swift/model/models/stepfun.py` | Step-Audio 2 mini 加载器 | 8B 原生语音对话与工具调用 | Apache-2.0，轻量级原生 S2S 微调优选 |
| 9 | `llama3_1_omni` | `swift/model/models/llama.py` | LLaMA-Omni 加载器与模板 | Whisper + Llama-3.1-8B 语音对话 | 上游权重受学术非商用与 Llama 社区条款约束 |
| 10 | `megrez_omni` | `swift/model/models/mllm.py` / `megrez.py` | Megrez-Omni 加载器与模板 | 轻量端侧图文音三模态模型 | 适合单卡端侧压缩与多模态指令微调 |
| 11 | `xcomposer2_5_ol_audio` | `swift/model/models/internlm.py` | InternLM-XComposer2.5-OL 音频分支 | 图文音实时交互主干 | 依赖音频分支独立对齐投影器 |

### 2.2 单卡 Audio LM LoRA 微调配方（`[A-一手源码核验]`）

针对音频理解或领域 ASR 适配，核验 `examples/train/multimodal/audio.sh` 可见最简生产基线：冻结视觉/音频编码塔与跨模态对齐器，仅在主干线性层挂载 `rank=8, alpha=32` 的 LoRA 适配器，即可在单张 24～48 GiB GPU 上完成 `Qwen2-Audio-7B-Instruct` 的领域微调。

```bash
# 源码位置：ms-swift-fork/examples/train/multimodal/audio.sh
CUDA_VISIBLE_DEVICES=0 \
swift sft \
    --model Qwen/Qwen2-Audio-7B-Instruct \
    --dataset 'speech_asr/speech_asr_aishell1_trainsets:validation#20000' \
    --load_from_cache_file true \
    --split_dataset_ratio 0.01 \
    --tuner_type lora \
    --torch_dtype bfloat16 \
    --num_train_epochs 1 \
    --per_device_train_batch_size 1 \
    --per_device_eval_batch_size 1 \
    --learning_rate 1e-4 \
    --lora_rank 8 \
    --lora_alpha 32 \
    --target_modules all-linear \
    --freeze_vit true \
    --freeze_aligner true \
    --gradient_accumulation_steps 16 \
    --eval_steps 100 \
    --save_steps 100 \
    --save_total_limit 2 \
    --logging_steps 5 \
    --max_length 2048 \
    --output_dir output/qwen2_audio_lora \
    --warmup_ratio 0.05 \
    --dataloader_num_workers 4
```

自定义音频指令微调数据集统一采用 JSONL 格式，消息正文中以 `<audio>` 占位符标示音频插入位置，并在同级 `audios` 字段中按顺序填入音频绝对路径。微调阶段若需保留通用文本能力，建议把 `freeze_aligner` 设为 `false` 的同时混入 30%～50% 纯文本指令回放样本。

```json
{"messages": [{"role": "user", "content": "<audio>请转写这段语音并判断说话人情绪。"}, {"role": "assistant", "content": "转写：航班又延误两小时了。\n情绪：愤怒"}], "audios": ["/data/wavs/clip_001.wav"]}
```

### 2.3 四模态 Omni DeepSpeed ZeRO-2 联合微调配方（`[A-一手源码核验]`）

当同一批次同时混入文本、图像、音频与视频四类样本时，视觉帧数与分辨率上限会直接决定激活显存峰值。核验 `examples/train/multimodal/omni/sft.sh` 可见官方 4×35 GiB 标准配方通过环境变量显式收紧 `VIDEO_MAX_PIXELS`、`FPS_MAX_FRAMES` 与 `MAX_PIXELS`，并配合 `--deepspeed zero2` 完成四模态联训：

```bash
# 源码位置：ms-swift-fork/examples/train/multimodal/omni/sft.sh（4 * 35 GiB）
nproc_per_node=4

# 注意：若切换至 DeepSpeed ZeRO-3，必须改为 ENABLE_AUDIO_OUTPUT=0（机理见 §2.4）
CUDA_VISIBLE_DEVICES=0,1,2,3 \
ENABLE_AUDIO_OUTPUT=1 \
NPROC_PER_NODE=$nproc_per_node \
VIDEO_MAX_PIXELS=50176 \
FPS_MAX_FRAMES=12 \
MAX_PIXELS=1003520 \
swift sft \
    --model Qwen/Qwen2.5-Omni-7B \
    --dataset 'AI-ModelScope/alpaca-gpt4-data-zh#2000' \
              'AI-ModelScope/LaTeX_OCR:human_handwrite#2000' \
              'speech_asr/speech_asr_aishell1_trainsets:validation#2000' \
              'swift/VideoChatGPT:all#2000' \
    --load_from_cache_file true \
    --split_dataset_ratio 0.01 \
    --tuner_type lora \
    --torch_dtype bfloat16 \
    --num_train_epochs 1 \
    --per_device_train_batch_size 1 \
    --per_device_eval_batch_size 1 \
    --learning_rate 1e-4 \
    --lora_rank 8 \
    --lora_alpha 32 \
    --target_modules all-linear \
    --freeze_vit true \
    --freeze_aligner true \
    --gradient_accumulation_steps $(expr 16 / $nproc_per_node) \
    --eval_steps 50 \
    --save_steps 50 \
    --save_total_limit 2 \
    --logging_steps 5 \
    --max_length 2048 \
    --output_dir output/qwen25_omni_4mod \
    --warmup_ratio 0.05 \
    --dataloader_num_workers 4 \
    --deepspeed zero2
```

同仓库还提供两项直接复用的配套脚本：一是 `examples/train/packing/qwen2_5_omni.sh`，在四模态短样本居多时开启序列打包以减少填充算力浪费；二是 `examples/export/quantize/omni/gptq.sh`，用于在微调完成后对 Thinker 主干执行 GPTQ 量化导出，同时保持前端与声码器精度不被破坏。

### 2.4 DeepSpeed ZeRO-3 `ENABLE_AUDIO_OUTPUT=0` 陷阱逐行机理剖析（`[A-一手源码核验]`）

在 `examples/train/multimodal/omni/sft.sh` 第 5 行与 `docs/source/Instruction/Command-line-parameters.md` 第 890 行中，官方反复提示：**使用 DeepSpeed ZeRO-3 训练 Qwen2.5-Omni 或 Qwen3-Omni 时，必须设置 `ENABLE_AUDIO_OUTPUT=0`（或 `False`）**。许多工程师在多卡微调时忽略此标志，直接遭遇死锁、梯度同步超时或 `AssertionError`。

逐行核验 `swift/model/models/qwen.py` 与 `swift/model/utils.py`，其底层触发链路十分清晰：

1. **配置加载期实例化 Talker（`qwen.py` L1654–L1660 与 L1861–L1867）**：`Qwen2_5OmniLoader.get_config()` 与 `Qwen3OmniLoader.get_config()` 均通过 `get_env_args('ENABLE_AUDIO_OUTPUT', bool, None)` 读取环境变量。若未显式设为 `0`，则沿用检查点 `config.json` 中默认的 `enable_audio_output = True`，导致 `from_pretrained()` 将 `model.thinker`、`model.talker` 与 `model.token2wav` 全部实例化进计算图。
2. **前向传播定向劫持至 Thinker（`qwen.py` L1667、L1876 与 `use_submodel_func`）**：加载完成后，两类 Loader 立即调用 `swift/model/utils.py` 中的 `use_submodel_func(base_model, 'thinker')`，把顶层模型的 `forward`、`generate`、`get_input_embeddings` 与 `gradient_checkpointing_enable` 全部重写为直接转发给 `base_model.thinker`。因此，整个 SFT 训练步只会经过 `thinker` 及其音视频编码塔，`talker` 与 `token2wav` 参数从未参与前向和反向传播。
3. **ZeRO-2 静默容忍 vs. ZeRO-3 分片钩子死锁**：在 **DeepSpeed ZeRO-2** 下，模型参数本身不跨卡切分，未参与前向的 `talker` 参数只多占一份静态显存，不会阻断梯度归约；但在 **DeepSpeed ZeRO-3** 下，引擎初始化阶段会对模块树中所有已注册子模块安装参数分片与前向/反向 `all-gather` 生命周期钩子。由于 `talker` 参数既被 ZeRO-3 切分纳管，又被 `use_submodel_func` 永久绕过，极易在参数收集计数、混合精度检查点保存或跨 rank 同步屏障处触发状态不一致与通信卡死，同时白白消耗大量分片显存。

```python
# 关键核验片段：ms-swift-fork/swift/model/models/qwen.py (L1861-L1881, Qwen3OmniLoader)
def get_config(self, model_dir: str):
    self._check_qwen_omni_utils()
    config = super().get_config(model_dir)
    enable_audio_output = get_env_args('ENABLE_AUDIO_OUTPUT', bool, None)
    if enable_audio_output is not None:
        config.enable_audio_output = enable_audio_output
    return config

def get_model(self, model_dir: str, config, processor, model_kwargs):
    ...
    model = super().get_model(model_dir, config, processor, model_kwargs)
    _compat_qwen3_omni_mixed_data(model.thinker, processor)
    base_model = model.model if 'AWQ' in model.__class__.__name__ else model
    use_submodel_func(base_model, 'thinker')  # 顶层 forward 仅路由至 thinker
    patch_get_input_embeddings(base_model.thinker.visual, 'patch_embed')
    patch_get_input_embeddings(base_model.thinker.audio_tower, 'conv_out')
    return model
```

**工程规避与权重回拼策略**：

- **ZeRO-3 或 Megatron-Core 训练 Thinker 时**：务必在命令行前置 `ENABLE_AUDIO_OUTPUT=0`，使 `from_pretrained()` 在建图前即跳过 `talker` 与 `token2wav` 加载；推理阶段若需恢复语音输出，直接以 LoRA 适配器挂载回含 Talker 的完整基座权重，或将合并后的 Thinker 权重覆盖回原全模态目录即可。
- **若确实要端到端微调 Talker 语音生成**：不应在 `use_submodel_func(base_model, 'thinker')` 路径下开启 ZeRO-3，而应采用解耦两阶段训练，先训 Thinker 再冻结并用专用脚本对齐 Talker 语音词元（见手册 04 中 `Gander` 的 Stage 1 / Stage 2 分离设计）。

### 2.5 Qwen3-Omni-30B-A3B MoE 的三种并行配方（`[A-一手源码核验]`）

面对 `Qwen3-Omni-30B-A3B-Instruct` 这类 30.5B 总参、3.3B 激活的稀疏专家全模态模型，`ms-swift-fork` 提供了从 Transformers 到 Megatron-Core 的三级阶梯配方，且在 `examples/ascend/train/qwen3_omni/` 中同步收录了昇腾 NPU 适配脚本：

- **阶梯一（Transformers + Packing，2×48 GiB）**：`examples/models/qwen3_omni/transformers.sh`，开启 `--packing true --attn_impl flash_attn --gradient_checkpointing true`，适合中小规模指令验证。
- **阶梯二（Transformers + ZeRO-3 + Grouped MM，2×60 GiB）**：`examples/models/qwen3_omni/zero3.sh`，核心在于引入 `--experts_impl grouped_mm --padding_free true --deepspeed zero3`，把稀疏专家路由矩阵乘合并为单次分组 GEMM，避免逐专家小核启动开销（实战启动时建议同步显式附加 `ENABLE_AUDIO_OUTPUT=0`）。
- **阶梯三（Megatron-Core 专家并行 `EP=2`，2×50 GiB）**：`examples/megatron/multimodal/omni/moe.sh`，在长序列高吞吐场景下综合效率最高，核心 CLI 如下：

```bash
# 源码位置：ms-swift-fork/examples/megatron/multimodal/omni/moe.sh（2 * 50 GiB）
PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True' \
ENABLE_AUDIO_OUTPUT=0 \
NPROC_PER_NODE=2 \
IMAGE_MAX_TOKEN_NUM=1024 \
VIDEO_MAX_TOKEN_NUM=128 \
FPS_MAX_FRAMES=12 \
CUDA_VISIBLE_DEVICES=0,1 \
megatron sft \
    --model Qwen/Qwen3-Omni-30B-A3B-Instruct \
    --save_safetensors true \
    --merge_lora false \
    --dataset 'AI-ModelScope/alpaca-gpt4-data-zh#10000' \
              'AI-ModelScope/LaTeX_OCR:human_handwrite#5000' \
              'speech_asr/speech_asr_aishell1_trainsets:validation#5000' \
    --load_from_cache_file true \
    --tuner_type lora \
    --lora_rank 8 \
    --lora_alpha 32 \
    --target_modules all-linear \
    --sequence_parallel true \
    --packing true \
    --freeze_llm false \
    --freeze_vit true \
    --freeze_aligner true \
    --split_dataset_ratio 0.01 \
    --expert_model_parallel_size 2 \
    --moe_permute_fusion true \
    --moe_grouped_gemm true \
    --moe_shared_expert_overlap true \
    --moe_aux_loss_coeff 1e-3 \
    --micro_batch_size 1 \
    --global_batch_size 4 \
    --recompute_granularity full \
    --recompute_method uniform \
    --recompute_num_layers 1 \
    --finetune true \
    --cross_entropy_loss_fusion true \
    --lr 1e-4 \
    --lr_warmup_fraction 0.05 \
    --min_lr 1e-5 \
    --num_train_epochs 1 \
    --output_dir megatron_output/Qwen3-Omni-30B-A3B-Instruct \
    --eval_steps 100 \
    --save_steps 100 \
    --max_length 4096 \
    --dataloader_num_workers 8 \
    --dataset_num_proc 8
```

该配方有四个面向 MoE 全模态的精细开关：`--moe_permute_fusion true` 与 `--moe_grouped_gemm true` 融合词元重排和分组专家乘加；`--moe_shared_expert_overlap true` 把共享专家计算与跨卡专家通信重叠掩盖；`--moe_aux_loss_coeff 1e-3` 防止音频词元全部塌缩进少数专家导致负载失衡；`--cross_entropy_loss_fusion true` 消除大词表 `logits` 显存尖峰。

### 2.6 Omni GRPO 与 GSPO 后训练源码与配方（`[A-一手源码核验]`）

核验 `swift/rl_core/grpo_algorithm.py`、`swift/rlhf_trainers/grpo_trainer.py`、`swift/megatron/trainers/grpo_trainer.py` 与 `swift/ray/megatron/grpo_trainer.py`，`ms-swift-fork` 已将在线强化学习从单机 Hugging Face 扩展到 Megatron 与 Ray 共置/分离架构，并原生覆盖 **GRPO**、**GSPO**、**RLOO**、**REINFORCE++**、**SAPO**、**CHORD**、**FIPO** 与 **TreePO** 等策略族。

在 `swift/rl_core/grpo_algorithm.py` 中，`compute_rewards_per_func()` 接收批内在线生成的 `GRPOSample` 列表，自动检测每个奖励函数属于同步规则校验器、异步协程（经 `asyncio.run` 执行）还是神经网络 `nn.Module` 奖励插件，最终拼出形状 `[N, n_funcs]` 的奖励矩阵并加权计算组内相对优势。

#### 配方 A：Qwen2.5-Omni-7B 多模态 GRPO（4×50 GiB，ZeRO-2）

```bash
# 源码位置：ms-swift-fork/examples/train/grpo/qwen2_5_omni/grpo.sh（4 * 50 GiB）
MAX_PIXELS=1003520 \
NPROC_PER_NODE=4 \
ENABLE_AUDIO_OUTPUT=1 \
CUDA_VISIBLE_DEVICES=0,1,2,3 \
swift rlhf \
    --rlhf_type grpo \
    --model Qwen/Qwen2.5-Omni-7B \
    --reward_funcs external_r1v_acc format \
    --reward_weights 1 0.5 \
    --tuner_type lora \
    --lora_rank 8 \
    --lora_alpha 32 \
    --target_modules all-linear \
    --torch_dtype bfloat16 \
    --dataset lmms-lab/multimodal-open-r1-8k-verified#1000 \
    --load_from_cache_file true \
    --external_plugins examples/train/grpo/plugin/plugin.py \
    --max_completion_length 2048 \
    --num_train_epochs 1 \
    --per_device_train_batch_size 2 \
    --per_device_eval_batch_size 2 \
    --learning_rate 1e-5 \
    --gradient_accumulation_steps 1 \
    --max_length 8192 \
    --num_generations 8 \
    --temperature 1.0 \
    --top_p 0.99 \
    --top_k 50 \
    --system 'examples/train/grpo/prompt.txt' \
    --deepspeed zero2 \
    --log_completions true \
    --output_dir output/qwen25_omni_grpo
```

#### 配方 B：GSPO 序列级重要性采样核心开关（`[A-一手源码核验]`）

对于 MoE 全模态主干（如 Qwen3-Omni），词元级重要性采样比率在专家路由抖动与长思维链下极易发生高方差崩塌。核验 `examples/train/grpo/internal/gspo.sh`，GSPO（`arXiv:2507.18071`）在 `ms-swift` 中通过五个精准超参切换：

- `--importance_sampling_level sequence`：将重要性比率从词元级切换为长度归一化的序列几何平均 $\bar{\rho}_j(\theta)$；
- `--epsilon 3e-4 --epsilon_high 4e-4`：采用显著收窄的序列级非对称裁剪区间（远小于常规 PPO/GRPO 的 `0.2`）；
- `--beta 0.0`：在纯可验证规则奖励任务中关闭静态参考模型 KL 惩罚，允许策略自由探索更优声学推理路径；
- `--steps_per_generation 32`：对应论文第 5.1 节把每批 Rollout 切分为 4 个小批更新（在 HF GRPO 引擎下按微批计数，即 `4 * gradient_accumulation_steps`）；
- `--use_vllm true --vllm_mode colocate --offload_optimizer true --offload_model true --sleep_level 1`：在采样与训练间同卡休眠腾挪显存，大幅提升长思维链吞吐。

---

## 3. 分布式多模态 RL：`verl` 与 `verl-omni` 配方（`[B-官方文档与论文]` / `[C-隔离环境复现配方]`）

当强化学习步入 30B+ MoE 规模或多节点音视频长序列采样时，Rollout 生成往往占据 70% 以上的端到端墙钟时间。字节跳动开源的 `verl-project/verl`（原 `volcengine/verl`，Apache-2.0）及其官方全模态扩展 `verl-project/verl-omni`（Apache-2.0）通过 HybridFlow 架构将 FSDP/Megatron 训练进程与 `vllm-omni` 异步推理进程解耦，成为大规模 Omni RLVR 的主力引擎。

### 3.1 `verl-omni` 驱动 Qwen3-Omni Thinker GRPO/GSPO 配方（`[C-隔离环境复现配方]`）

使用 `verl-omni` 前必须导出 `VERL_USE_EXTERNAL_MODULES=verl_omni` 以注册全模态数据整理器与 `vllm_omni` Rollout 后端。仓库内置了预置配方 `examples/gspo_trainer/qwen3_omni/run_qwen3_omni_thinker_gspo_lora_avqa_v1.sh`，最小通用启动命令如下：

```bash
export VERL_USE_EXTERNAL_MODULES=verl_omni

python3 -m verl_omni.trainer.main_omni \
  config=omni_trainer.yaml \
  data.train_files="$HOME/data/avqa_r1/train.parquet" \
  data.val_files="$HOME/data/avqa_r1/test.parquet" \
  actor_rollout_ref.model.path="Qwen/Qwen3-Omni-30B-A3B-Instruct" \
  actor_rollout_ref.actor.strategy=fsdp \
  actor_rollout_ref.actor.ppo_mini_batch_size=15 \
  actor_rollout_ref.rollout.name=vllm_omni \
  actor_rollout_ref.rollout.tensor_parallel_size=2 \
  algorithm.adv_estimator=grpo \
  algorithm.use_kl_in_reward=False \
  reward.reward_manager.source=register \
  reward.reward_manager.name=naive \
  trainer.total_training_steps=100 \
  trainer.default_local_dir="./checkpoints/qwen3_omni_rlvr"
```

### 3.2 面向音频任务的可验证奖励插件（RLVR）设计模板（`[B-官方文档与论文]`）

正文第 11 章指出，音频推理模型若仅用粗放规则奖励且放任无限长文本思维链，容易陷入“文本代理推理”导致的倒置扩展（见 Step-Audio-R1 `arXiv:2511.15848`）。在 `ms-swift` 的 `--external_plugins` 或 `verl-omni` 的自定义 `reward_manager` 中，推荐按任务类型组合以下可验证信号：

| 任务类别 | 主可验证准确率奖励 $R_{\mathrm{acc}}$ | 辅助格式与防退化惩罚 | 工程防作弊要点 |
| :--- | :--- | :--- | :--- |
| **ASR / 语码转换转写** | $\max(0, 1 - \mathrm{WER}(y, y^*))$ 或 $\mathbb{I}[\mathrm{WER} < \tau]$ | 语种脚本一致性惩罚（防中英混说拉丁化） | 统一文本归一化规则，避免标点差异引发虚假梯度 |
| **声音事件定位（SED）** | 时间区间交并比 $\mathrm{tIoU}([t_s, t_e], [t_s^*, t_e^*])$ | 事件集合 F1 + 严格 JSON 时间戳解析校验 | 毫秒级边界无法靠语言先验蒙对，强迫模型锚定声学帧 |
| **多选题音频推理（MMAU/AVQA）** | 精确选项匹配 $\mathbb{I}[\hat{c} = c^*] \in \{0, 1\}$ | `<think>...</think><answer>...</answer>` 格式分 | 对简单感知题引入自适应长度惩罚，防无意义冗余思考 |
| **零样本 TTS 与表达力** | 冻结 ASR WER + WavLM `SIM-o` + UTMOS / SER | 非言语发声 `NV-CER`（笑声/叹息）与时长异常惩罚 | 若使用离散词元，可优先用 CosyVoice 3 的 **DiffRO** 可微直通梯度替代黑盒采样 |
| **全双工轮次控制（DuplexPO）** | 仅在动态关键窗口计算因子化对话奖励 `FCDR` | 分离“何时说/退让”与“说什么”两条奖励轴 | 防止模型靠一直沉默刷低误打断率，或靠强行抢话刷高信息量 |

```python
# 最小音频时序定位 + 格式校验 RLVR 插件骨架（兼容 ms-swift / verl-omni）
import re


def compute_tiou(pred_span: tuple[float, float], gold_span: tuple[float, float]) -> float:
    ps, pe = min(pred_span), max(pred_span)
    gs, ge = min(gold_span), max(gold_span)
    inter = max(0.0, min(pe, ge) - max(ps, gs))
    union = max(pe, ge) - min(ps, gs)
    return inter / union if union > 1e-6 else 0.0


def audio_temporal_rlvr_reward(completion: str, gold_span: tuple[float, float]) -> float:
    fmt_ok = bool(re.fullmatch(r"\s*<think>.*?</think>\s*<answer>.*?</answer>\s*", completion, re.S))
    ans_match = re.search(r"<answer>\s*\[(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\]\s*</answer>", completion)
    tiou = compute_tiou((float(ans_match.group(1)), float(ans_match.group(2))), gold_span) if ans_match else 0.0
    # 防止过长无效文本代理思维链稀释声学注意力
    think_match = re.search(r"<think>(.*?)</think>", completion, re.S)
    len_pen = 0.1 if (think_match and len(think_match.group(1)) > 1600) else 0.0
    return 1.0 * tiou + 0.2 * float(fmt_ok) - len_pen
```

---

## 4. 大规模音频数据工程：`Emilia-Pipe`、`Lhotse` 与 `varlen` 打包（`[B-官方文档与论文]` / `[C-隔离环境复现配方]`）

当音频预训练规模从千小时（LibriSpeech）跃迁至十万至百万小时级别（Emilia 101k+ h、YODAS v3 1.1M+ h、MiMo-Audio 100M+ h）时，常规 POSIX 零散小文件随机读取会迅速击穿文件系统 inode 与磁盘 IOPS，而固定批大小则会因音频时长方差巨大（2 s 与 30 s 同批）造成超过 60% 的 GPU 计算浪费。

### 4.1 `Emilia-Pipe` 与 `Emilia2` 野外音频清洗六阶段流水线（`[B-官方文档与论文]`）

由 Amphion 开源的 `Emilia-Pipe`（`arXiv:2407.05361`）源码位于 `open-mmlab/Amphion/tree/main/preprocessors/Emilia`，与其 2026 年演进版 `Emilia2`（`arXiv:2611.13614`）共同确立了从播客、访谈等野外音轨构建高保真 TTS 与语音模型语料的六步标准：

1. **格式与响度标准化**：将异构封装（MP3/M4A/Opus/MP4）统一解码重采样为 **24 kHz 单声道 WAV** 并执行目标响度归一化。
2. **背景音乐与人声分离**：剥离片头片尾配乐、环境伴奏与过渡音效，仅保留干净前景人声，防止后续生成模型在静默处幻觉出背景乐。
3. **说话人日志（Diarization）**：将多方访谈流切分为单一说话人片段，确保零样本音色克隆训练样本内部音色纯净。
4. **精细 VAD 切句**：按自然语流停顿裁切为 **3～30 秒**片段，过短样本缺乏韵律上下文，过长样本则推高注意力显存峰值。
5. **批量 ASR 与词级对齐（`WhisperX`）**：结合 VAD 分块批量转写并生成词级时间戳，同时支持语种自动识别与置信度打分。
6. **多维质检过滤**：剔除字符/时长比例异常、解码循环重复以及 **DNSMOS 综合分低于 3.0** 的低信噪比片段。

> **合规提醒（数据许可传染）**：`Emilia-Pipe` 工具链代码本身遵循 MIT 许可，但公开预处理的 `amphion/Emilia-Dataset` 权重/数据归属 **CC-BY-NC-4.0** 非商用条款。多个热门开源模型（如 `F5-TTS`、`Spark-TTS`、`X-Codec 2.0`）正是由于直接使用了 Emilia 语料，导致代码虽为 MIT/Apache-2.0 而预训练权重只能限定为非商用。构建商业模型时，应使用 `Emilia-Pipe` 流水线清洗自有授权或 CC0/CC-BY 洁净音源，而不要直接混入 NC 数据集。

### 4.2 `Lhotse` 动态时长分桶、`WebDataset` 顺序分片与 `varlen` 序列打包（`[C-隔离环境复现配方]`）

生产级语音与全模态数据加载普遍采用三层协同基础设施：

- **顺序分片存储（`WebDataset` / `Lhotse Shar`）**：将数百万条短音频、转写 JSON 与说话人元数据打包为 256 MiB～1 GiB 连续 `.tar` 分片，通过对象存储（S3/GCS/OSS）或本地 NVMe 顺序流式读取，彻底消除随机寻道瓶颈。
- **时长感知动态分桶（`Lhotse` `DynamicCutSampler`）**：按音频时长排序分桶，以每批总时长上限 `max_duration`（例如 180 s～300 s）取代固定 `batch_size`，把同批填充率压低至 5% 以下；同时原生支持分布式 rank 切分与可断点续训的状态化采样器（应对抢占式 GPU 节点）。
- **无填充序列打包（FlashAttention-2 `varlen` / `cu_seqlens`）**：在 Stage 2 长上下文多模态预训练（8k～32k 词元）中，把多段独立的“音频词元 + 文本词元”样本首尾拼接成满载序列，通过累积长度数组 `cu_seqlens` 构造块对角因果注意力掩码，既杜绝跨样本注意力泄漏，又消除填充位计算。

```python
# 隔离环境最小配方：Lhotse Shar + DynamicCutSampler + FlashAttention varlen 边界组装
from lhotse import CutSet
from lhotse.dataset.sampling import DynamicCutSampler
import numpy as np


def build_lhotse_varlen_batch(shar_dirs: list[str], max_duration: float = 180.0, token_hz: float = 12.5):
    cuts = CutSet.from_shar(in_dir=shar_dirs[0], shuffle_shards=True)
    sampler = DynamicCutSampler(
        cuts,
        max_duration=max_duration,
        shuffle=True,
        drop_last=True,
    )
    first_batch = next(iter(sampler))
    # 将变长音频序列拼接为一维无填充流，并生成 FlashAttention varlen 所需的 cu_seqlens
    seq_lens = [max(1, int(round(c.duration * token_hz))) for c in first_batch]
    cu_seqlens = np.zeros(len(seq_lens) + 1, dtype=np.int32)
    cu_seqlens[1:] = np.cumsum(seq_lens)
    max_seqlen = int(max(seq_lens))
    return len(first_batch), cu_seqlens, max_seqlen
```

---

## 5. 主流开源语音与全模态训练框架横评（`[B-官方文档与论文]`）

除 `ms-swift` 与 `verl-omni` 之外，语音与全模态训练生态形成了清晰的纵向分工：一端是以 `ESPnet`、`WeNet`、`NeMo` 为代表的经典语音全栈框架，另一端是以 `SLAM-LLM`、`Amphion`、`LLaMA-Factory`、`Unsloth` 为代表的快速科研与轻量微调框架。下表对照 7 个高频开源框架（许可边界核验自 `SOURCES.lock.json` Cat 4）：

| 框架与官方仓库 | 核心定位与代表模型 | 数据与分布式能力 | 许可与商业合规提醒 | 适用场景建议 |
| :--- | :--- | :--- | :--- | :--- |
| **[espnet/espnet](https://github.com/espnet/espnet)** | 学术界全能语音工具箱（ASR、TTS、ST、SE、Codec、**ESPnet-SpeechLM**） | Kaldi 风格多阶段配方，对接 `Lhotse` 与 VERSA 评测 | 代码 Apache-2.0；各配方数据与检查点许可差异大 | 端到端语音论文复现、编解码器训练与标准基线对照 |
| **[X-LANCE/SLAM-LLM](https://github.com/X-LANCE/SLAM-LLM)** | 轻量化 `音频编码器 + 投影器 + LLM` 科研框架（SLAM-ASR / SLAM-Omni） | 模块化 PyTorch 配方，快速替换 Whisper/WavLM 与投影器 | 核心 MIT；**部分第三方数据子配方含 GPL-3.0 声明** | 教学实验与快速验证跨模态适配器/投影器消融 |
| **[open-mmlab/Amphion](https://github.com/open-mmlab/Amphion)** | 语音与音乐生成及预处理全栈（`DualCodec`、`MaskGCT`、`Vevo`、`Emilia-Pipe`） | 内置野外语料清洗引擎与多款神经声码器/编解码器 | 代码 MIT；**配套 Emilia 预训练权重/语料受 CC-BY-NC-4.0 约束** | 自研神经编解码器、歌声转换与清洗自有商业语料 |
| **[wenet-e2e/wenet](https://github.com/wenet-e2e/wenet)** | 工业级流式/离线统一 ASR（U2/U2++ DCT Conformer、OSUM 多任务语音理解） | 原生 WebDataset 分片流式加载 + 生产级 ONNX/C++ 导出 | 代码 Apache-2.0，商用友好 | 企业级低延迟流式 ASR 与自研中文/方言多任务语音模型 |
| **[NVIDIA/NeMo](https://github.com/NVIDIA/NeMo)** | 企业级语音与多模态套件（Parakeet-TDT、Canary、Sortformer） | 深度集成 `Lhotse` Shar、Megatron-Core 与 FP8 训练 | 代码 Apache-2.0；**Parakeet v2/v3 与 Canary v2 为 CC-BY-4.0，但 Sortformer 与 Canary v1 为 CC-BY-NC-4.0** | 大规模工业 ASR 训练与直连 TensorRT-LLM/Triton 生产部署 |
| **[hiyouga/LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory)** | 低门槛 YAML 驱动微调套件（支持 Qwen2-Audio、Qwen2.5-Omni、MiniCPM-o） | 支持 LoRA/QLoRA、DPO、PPO、DeepSpeed/FSDP | 代码 Apache-2.0，继承目标模型与数据许可 | 团队已有 YAML 工程体系且侧重单工多模态 SFT/DPO |
| **[unslothai/unsloth](https://github.com/unslothai/unsloth)** | 单卡极致显存优化 LoRA/QLoRA/GRPO（Whisper、Orpheus/CSM TTS、Gemma 3n/4） | 自定义 Triton 内核，最高 2× 加速与 70% 显存降幅 | **分层许可**：核心库 `unsloth/*` 为 Apache-2.0，**Studio UI 与 CLI 为 AGPL-3.0** | 单卡快速微调离散词元 TTS 与轻量多模态模型；商用勿打包 Studio UI |

---

## 6. 五大抗遗忘策略与训练排障检查清单（`[C-隔离环境复现配方]`）

将强文本 LLM 适配至语音或全模态领域时，常面临“语音税”、灾难性遗忘与任务过拟合三大退化。综合第 11 章原理与上述框架实操，下表给出五类抗遗忘机制的工程落点与七项高频训练故障的快速定位表。

### 6.1 五类抗遗忘机制的训练配置落点

| 抗遗忘机制 | 代表模型与出处 | 在 `ms-swift` / `NeMo` / 自定义脚本中的落地方式 |
| :--- | :--- | :--- |
| **冻结主干 + 模态专属路由（MoLoRA）** | `Phi-4-Multimodal`（`2503.01743`）、`Freeze-Omni`（`2411.00774`） | 锁死基座 LLM 权重，为音频和视觉分配独立 LoRA 适配器与投影器，彻底隔绝跨模态梯度冲突 |
| **Stage 3 激活调优（Activation Tuning）** | `SALMONN`（`2310.13289`） | 当短任务 SFT 导致跨模态推理钝化时，推理期调低 LoRA 缩放因子 $\alpha / r$ 生成长回复，再微调约 12 步恢复泛化 |
| **自生成跨模态上下文蒸馏** | `DiVA`（`2410.02678`）、`DeSTA2.5-Audio`（`2507.02768`） | 以原冻结文本 LLM 对转写/元数据生成的分布为教师，通过 KL 蒸馏对齐音频侧条件输出，保持原分布零偏移 |
| **高比例纯文本回放与交错预训练** | `Moshi`（50% 文本）、`MiMo-Audio`（2.6T 文本 : 2.4T 音频） | 全参数持续预训练阶段维持 40%～50% 纯文本或合成文本-语音词元交错批，守住数学、代码与指令遵循底线 |
| **Thinker–Talker 双系统解耦** | `Qwen2.5/3-Omni`、`MiniCPM-o 4.5`、`Gander` | 推理主干仅预测文本词元与高层隐态，语音词元交叉熵梯度限定在独立 Talker 内部，不冲击语义空间 |

### 6.2 多卡音频/全模态训练高频排障矩阵

| 故障现象 | 高概率根因 | 验证与定位动作 | 推荐工程修复 |
| :--- | :--- | :--- | :--- |
| **ZeRO-3 启动后卡死或保存报错** | Qwen-Omni 未设 `ENABLE_AUDIO_OUTPUT=0`，Talker 参数被分片但未前向 | 检查日志中是否加载 `talker` 模块与 `use_submodel_func` 路径 | 前置 `ENABLE_AUDIO_OUTPUT=0`；或退回 ZeRO-2 / 切至 Megatron `EP` |
| **偶发 OOM 且显存随步数剧烈震荡** | 混入超长音频/高帧率视频未限幅，或未启用动态分桶与 packing | 统计批内音频最大秒数与视觉词元数 | 限制 `FPS_MAX_FRAMES` 与 `VIDEO_MAX_PIXELS`，改用 `DynamicCutSampler` 或 `--packing true` |
| **MoE 音频 SFT / RL 损失突然发散** | 音频词元路由集中到少数专家，或词元级重要性比率方差爆炸 | 监控各层专家负载熵与最大 IS 比率 `max_ratio` | 开启 `--moe_aux_loss_coeff 1e-3`；RL 阶段改用 **GSPO**（`--importance_sampling_level sequence`） |
| **GRPO 奖励停滞且梯度趋近于零** | 同组 $G$ 条候选全对或全错，组内奖励标准差 $\sigma_r = 0$（零方差坍塌） | 记录每步 `zero_std_ratio` 指标 | 增大组大小 $G \ge 8$、提高采样温度或引入连续分档奖励（如 `tIoU`、`1 - WER`）与难度过滤 |
| **音频 CoT 越长准确率反而越低** | 触发倒置扩展，模型忽略声学细节仅靠粗糙转写过度推理 | 抽检 `<think>` 是否引用具体声学事件、音高或时间戳 | 引入 **MGRD** 声学锚定蒸馏数据，并对简单感知题施加自适应思考长度惩罚 |
| **微调后模型正常，但商用审核被拒** | 训练混合集混入了 Emilia / WenetSpeech / AudioFlamingo 等 NC 数据或权重 | 核查训练清单与 `SOURCES.lock.json` 四层许可矩阵 | 仅使用 Apache-2.0/MIT/CC-BY 商业洁净基座，并用 `Emilia-Pipe` 重洗自有或 CC0/CC-BY 音源 |
| **LoRA 合并后 ASR/语音指令表现倒退** | 误改了音频编码器降采样率、缺失 `pad_token_id` 补丁或文本回放比例过低 | 对比微调前后在标准文本基准与音频基准的同步变化 | 固定检查点处理器版本（如 `qwen_omni_utils>=0.0.9`），并补足 30%～50% 纯文本回放 |

---

## 延伸与关联导航

- 数学原理与 RL 完整推导：详见正文第 11 章与附录 C `§21.1`。
- 零 GPU 复现 GRPO、GSPO 与 DiffRO 梯度：详见 [手册 05](05_exercises_audio_and_labs.md) 中的 `E11-01`～`E11-18` 与 Lab 5。
- 上游训练框架与许可台账：详见 [`SOURCES.lock.json`](../SOURCES.lock.json) 与 [手册 06](06_benchmarks_errata_and_licenses.md)。
