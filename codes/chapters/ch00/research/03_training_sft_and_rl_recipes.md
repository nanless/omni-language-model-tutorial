# 手册 03 · 预训练、多模态 SFT 与音频 RL 源码实录（HB-03）

🌐 **简体中文** ｜ [English](../research_en/03_training_sft_and_rl_recipes.md)

> **初学者四问导读卡**
>
> - **什么时候看这篇**：学完正文卷四 [第 23～26 章](../../../../chapters/20_data-pipelines-scaling-omni-pretraining.md) 的数据工程、抗遗忘微调与音频强化学习及 [第 27 章](../../../../chapters/32_audio-llm-safety-attacks-guardrails.md) 安全护栏后，准备在单卡 `1×A800-80GB` 或多卡集群上动手微调 `Qwen3-ASR` / `Qwen-Omni` 或排障 FSDP2 / ZeRO-3 / GRPO 时看这篇。
> - **看完能解决什么**：先在 3 条真实人声样本上用 10 分钟跑通完整单卡 LoRA 过拟合预检，并掌握 `ENABLE_AUDIO_OUTPUT=0` 死锁根因、GSPO/DAPO 开关与无填充序列打包配方。
> - **10 分钟最小跑通路径**：直接执行 §1.1 的 3 样本预检脚本生成 `tiny_sft_3.jsonl` 并跑 30 步 `swift sft`（无 GPU 读者可先跑 §3.2 底部纯 CPU 奖励插件样例）。
> - **什么情况可以先跳过**：如果你目前只需部署现成开源模型做推理或搭建 WebRTC 语音智能体，可先跳过本篇直接看 `HB-02` 或 `HB-04`。

> **手册定位**（信息截止日期：2026-12-25；v3.0 卷八增订）：本手册对应正文卷四 [第 23 章](../../../../chapters/20_data-pipelines-scaling-omni-pretraining.md)（音频数据工程与全模态预训练）、[第 24 章](../../../../chapters/21_multimodal-sft-antiforget-offline-pref.md)（多模态指令微调与离线偏好）、[第 25 章](../../../../chapters/27_audio-online-rl-optimizers-engines.md)（在线音频强化学习上：优化器与显存账）、[第 26 章](../../../../chapters/28_audio-online-rl-grounding-mgrd-selfsup.md)（在线音频强化学习下：Thinker 四大战场与防作弊）、[第 27 章](../../../../chapters/32_audio-llm-safety-attacks-guardrails.md)（音频安全护栏与激活转向）、[第 28 章](../../../../chapters/33_deepfake-tfl-anonymization-watermarks.md)（伪造定位与神经水印）及 [附录 C §C.1](../../../../chapters/66_appendix-proofs-derivation.md#sec-c-1)。全篇按**“20 行 Hello-World + 参数红线 → 核心源码解剖（`ms-swift`）→ `verl-omni` RL 与数据工程配方 → 抗遗忘与排障 → 6 项多卡训练黑盒实操 → 26 篇 RL 扩展战域总表 → 单卡 `1×A800` 实存配方脚本（`r01/r02/r03/r07`）”**逐步展开，帮助读者先在 3 条样本上验证全链路无误，再平滑扩展至多卡 MoE 与强化学习。
>
> **证据徽章**：本页按 [`README.md`](README.md) 约定标注 **`[A-一手源码核验]`**、**`[B-官方文档与论文]`** 与 **`[C-隔离环境复现配方]`**；全部训练框架与模型家族注册表及四层许可统一归口交互式 [全景生态看板（ecosystem.html）](../../../../site/ecosystem.html#tab-repos) 与 [`SOURCES.lock.json`](../SOURCES.lock.json)。端到端双语 LoRA 综合实战详见 [手册 07 · 营 3](07_capstone_voice_agent_and_omni_sft.md#ws-03)。

---

<a name="sec-1"></a>

## 1. 20 行可运行 Hello-World、环境隔离与参数红线 `[Tier 1 单卡 GPU]`

许多初学者一上来就直接挂载 20,000 条语音样本跑多卡微调，等了几小时才发现 `<audio>` 占位符未展开、路径读错或显存溢出。正确做法是先用仓库自带的 3 段短 WAV 做一次 **10 分钟单卡过拟合预检**：只要 3 条样本能在 30 步内把 `train_loss` 压到 `0.1` 以下，就证明音频重采样、特征投影、词表对齐与反向传播全部通畅。

<a name="sec-1-1"></a>

### 1.1 20 行 3 样本过拟合预检（Hello-World）

先激活下方 §1.2 的 **Env A**，在仓库根目录运行这 20 行脚本。脚本直接读取仓库自带的 3 段完整真实人声母源（`assets/audio/real_voice/downloaded/`，权威语种与逐字转写均登记于 [`speech_sources.json`](../../../../assets/audio/real_voice/downloaded/speech_sources.json)），自动生成 `tiny_sft_3.jsonl` 并核对预期 12.5 Hz AuT token 长度：

```python
import json, pathlib, soundfile as sf

# 1) 直接复用仓库自带的 3 段完整真实人声母源，转写标签严格对齐 speech_sources.json
#    其中 zh_female_clean.wav 为 ch00_pcm_16bit.wav 的完整母源，
#    en_female_clean.wav 为 ch03_ref_clean.wav / ch03_rvq_q4_200bps.wav 的完整母源。
samples = [
    ("assets/audio/real_voice/downloaded/zh_female_clean.wav", "zh-CN", "就在天空中也显出将到新年的气象来。"),
    ("assets/audio/real_voice/downloaded/zh_male_clean.wav", "zh-CN", "但这桩古典，都是太虚幻境中之楼台亭阁。"),
    ("assets/audio/real_voice/downloaded/en_female_clean.wav", "en", "Who dares denounce her ordered plan with murderous intent."),
]

out_path = pathlib.Path("tiny_sft_3.jsonl")
with out_path.open("w", encoding="utf-8") as f:
    for rel, lang, transcript in samples:
        wav_path = str(pathlib.Path(rel).resolve())
        info = sf.info(wav_path)
        est_tokens = int(round(info.duration * 12.5))  # Qwen3-ASR / AuT 12.5 Hz 帧率估算
        prompt = "<audio>请准确转写这段中文语音内容。" if lang == "zh-CN" else "<audio>Transcribe this English speech accurately."
        rec = {
            "messages": [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": transcript},
            ],
            "audios": [wav_path],
        }
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"[Sanity] {pathlib.Path(rel).name:<22s} ({lang:<5s}) | {info.duration:.2f}s @ {info.samplerate}Hz -> ~{est_tokens} audio tokens")
```

> **真实标签对齐提醒**：上表 3 段完整母源来自公域 LibriVox 朗读，`zh_female_clean.wav`（`3.76 s` 中文普通话女声）与 `en_female_clean.wav`（`3.83 s` 英文女声）分别对应 `ch00_pcm_16bit.wav`（截 `0.10–2.10 s`）和 `ch03_ref_clean.wav` / `ch03_rvq_q4_200bps.wav`（截 `0.10–2.66 s`）的未截断原音。微调时不要把截断切片直接硬配整句文本或自编标签；若接入自有未标注音频切片，请先用基座 ASR（如 `Qwen3-ASR-1.7B`）做预转写，再人工核对起止边界后写入 JSONL。

确认终端打印出 3 条合法路径与 `47～50` 个音频 token 估算值后，在单张 16–24 GiB GPU 上执行 30 步过拟合冒烟测试（约 2～5 分钟即可观察 `loss` 从 `~2.5` 迅速收敛至 `< 0.1`）：

```bash
CUDA_VISIBLE_DEVICES=0 swift sft \
    --model Qwen/Qwen3-ASR-1.7B --dataset tiny_sft_3.jsonl \
    --tuner_type lora --torch_dtype bfloat16 --lora_rank 8 --lora_alpha 32 \
    --per_device_train_batch_size 1 --gradient_accumulation_steps 1 \
    --learning_rate 2e-4 --max_steps 30 --logging_steps 5 --output_dir output/sanity_3clips
```

> **零 GPU 读者替代入口 `[Tier 0 CPU 可跑]`**：若当前仅有一台普通笔记本，可直接运行 §3.2 底部自带测试入口的 `audio_temporal_rlvr_reward`，或执行 `.venv/bin/python -m codes.chapters.ch10.chapter10_experiments`，在纯 CPU 上验证 DPO、GRPO、GSPO 与 DiffRO 的解析梯度。

<a name="sec-1-2"></a>

### 1.2 隔离 GPU 训练环境与硬件显存基线（`[C-隔离环境复现配方]`）

教程根目录的 `.venv` 仅锁定 6 个零 GPU 轻量依赖，用于保障全书 338 道纯 NumPy 练习与离线 PDF 构建的跨平台确定性。不同音频 checkpoint 对 `transformers` 主版本存在互斥约束：现代 `Qwen3-ASR` / `Qwen2.5-Omni` / `Qwen3-Omni` 需 `transformers>=4.50`，而旧版 `Qwen2-Audio-7B` 锁定 `transformers==4.48.*`。请按模型家族用 `uv` 拆分独立环境：

```bash
# 环境 A（现代旗舰）：Qwen3-ASR / Qwen2.5-Omni / Qwen3-Omni / Gemma 4 / Voxtral（transformers>=4.50）
uv venv ~/venvs/omni-train-swift --python 3.11
source ~/venvs/omni-train-swift/bin/activate
uv pip install "torch>=2.5" "torchaudio>=2.5" "transformers>=4.50" "deepspeed>=0.15"
uv pip install "qwen-omni-utils>=0.0.9" "soundfile" "decord" "trl" "math_verify"
uv pip install "git+https://github.com/modelscope/ms-swift.git"

# 环境 A-Legacy（版本隔离）：仅用于复现旧版 Qwen2-Audio-7B 脚本（强制锁定 transformers==4.48.*）
uv venv ~/venvs/omni-train-qwen2audio --python 3.10
source ~/venvs/omni-train-qwen2audio/bin/activate
uv pip install "torch>=2.5" "torchaudio>=2.5" "transformers==4.48.*" "soundfile" "deepspeed>=0.15"
uv pip install "git+https://github.com/modelscope/ms-swift.git"

# 环境 B：verl + verl-omni 分布式多卡强化学习（FSDP/Megatron + vllm-omni Rollout）
uv venv ~/venvs/omni-rl-verl --python 3.11
source ~/venvs/omni-rl-verl/bin/activate
uv pip install "ray[default]" "vllm" "vllm-omni" "verl" "soundfile" "librosa"
git clone https://github.com/verl-project/verl-omni.git ~/src/verl-omni
uv pip install -e ~/src/verl-omni --no-deps
```

下表汇总本手册典型配方的实测卡数与单卡显存基线，便于在启动多卡作业前核对集群预算：

| 训练任务与模型 | 框架与并行策略 | 精度与关键特性 | 实测卡数 × 单卡显存 | 核心显存瓶颈 |
| :--- | :--- | :--- | :---: | :--- |
| **Qwen3-ASR-1.7B 单卡 LoRA（现代旗舰）** | `ms-swift` 单卡 `swift sft`（Env A） | BF16，AuT 12.5 Hz，`r=8`，`transformers>=4.50` | 1×16～24 GiB | 变长梅尔特征与多语长句注意力 |
| **Qwen2.5-Omni-7B Thinker 单卡 LoRA** | `ms-swift` 单卡 `swift sft`（Env A） | BF16，`ENABLE_AUDIO_OUTPUT=0`，冻结编码塔，`r=8` | 1×24～48 GiB | 卸载 Talker 后仅余 7B Thinker 与音视频激活 |
| **Qwen2-Audio-7B 单卡 LoRA（兼容基线）** | `ms-swift`（**独立 Env A-Legacy**） | BF16，冻结音频塔，`transformers==4.48.*` | 1×24～48 GiB | 变长梅尔激活与 `max_length=2048` |
| **Qwen2.5-Omni-7B 四模态 SFT** | `ms-swift` + DeepSpeed ZeRO-2 | BF16，LoRA `all-linear`，`ENABLE_AUDIO_OUTPUT=1` | 4×35 GiB | 音视频混合批激活与未卸载 Talker |
| **Qwen3-Omni-30B-A3B Transformers SFT** | `ms-swift` + FlashAttention 打包 | BF16，LoRA，`--packing true` | 2×48 GiB | 30.5B MoE 全权重驻留与专家激活 |
| **Qwen3-Omni-30B-A3B ZeRO-3 SFT** | `ms-swift` + DeepSpeed ZeRO-3 | BF16，`ENABLE_AUDIO_OUTPUT=0`，`grouped_mm` | 2×60 GiB | ZeRO-3 跨卡参数收集与 batch size 8 |
| **Qwen3-Omni-30B-A3B Megatron MoE** | `ms-swift` `megatron sft`（`EP=2`） | BF16，`ENABLE_AUDIO_OUTPUT=0`，SP + 全重计算 | 2×50 GiB | 专家并行 All-to-All 通信与打包长度 |
| **Qwen2.5-Omni-7B 多模态 GRPO/DAPO** | `ms-swift` `swift rlhf` + ZeRO-2 | BF16，LoRA，`G=8`，`max_length=8192` | 4×50 GiB | 8 路长回复采样激活与策略比率缓存 |
| **GSPO / SAPO 序列级全参数 RL** | `ms-swift` / `verl-omni` + vLLM | BF16，colocate vLLM，`sleep_level=1`，`G=16` | 8×80 GiB | 16 路 8k 思维链 Rollout 与 KV 显存 |

<a name="sec-1-3"></a>

### 1.3 关键参数红线表：为什么设它与设错的故障后果

在复制下方 30 行以上的生产 CLI 之前，先掌握这 8 个决定训练成败的核心开关：

| 参数 / 开关 | 为什么要设它 | 设错会触发什么故障 |
| :--- | :--- | :--- |
| **`ENABLE_AUDIO_OUTPUT=0`** | 建图前跳过 Talker 与 Token2Wav 加载，只让 Thinker 进入计算图 | 在 DeepSpeed ZeRO-3 下漏设会令 Talker 被分片纳管却从不前向，触发跨卡同步死锁与保存报错（详剖见 §2.4） |
| **`--freeze_vit true --freeze_aligner true`** | 小样本 SFT 冷启时冻结视觉与对齐器，保护底层多模态感知 | 冷启样本较少时，全量解冻可能损害通用感知能力；若要适配新方言或专业声学领域，再设 `freeze_aligner=false` 并配文本回放 |
| **文本回放比例**（$\rho_{\mathrm{txt}} \approx 0.5$） | 在音频指令微调中按 30%～50% 混入纯文本指令回放样本（多流 SFT 掩码与抗遗忘机理见 [`fig166`](../../../../figures/fig166_concept_multistream_sft_mask_antiforget.png) 与 [第 24 章](../../../../chapters/21_multimodal-sft-antiforget-offline-pref.md)） | 纯音频单任务微调不加回放会触发“语音税”遗忘，逻辑推理、代码与多轮遵循能力大幅滑坡 |
| **`--lora_rank 8 --lora_alpha 32`** | 保持缩放系数 $\alpha / r = 4$ 的经典经验比，兼顾表达力与稳定性 | 盲目拉高 `alpha` 相当于放大有效学习率导致损失震荡；`alpha` 过低则音频领域术语适配缓慢 |
| **`--num_generations 8`（`G`）** | 为每条提示在线采样 $G$ 条候选以估计组内基线均值与标准差 | $G$ 过小（如 `2`）导致优势估计高方差噪声；$G$ 过大按倍数撑爆长回复激活显存触发 OOM |
| **`--beta 0.0` / `use_kl_in_reward=False`** | 现代 GRPO/GSPO/DAPO 依靠裁剪上下界控步长，释放参考模型显存 | 强行施加过重 KL 惩罚会束缚声学思维链探索，且额外多占一份完整参考权重显存 |
| **`--moe_aux_loss_coeff 1e-3`** | 强制稀疏 MoE 路由器把音频 token 均衡分配给各专家子网络 | 关闭负载均衡损失后，音频 token 极易塌缩至少数热点专家，引发单卡显存尖峰与损失发散 |
| **`VIDEO_MAX_PIXELS` / `FPS_MAX_FRAMES`** | 为四模态混合批中的高分辨率长视频设置硬上限 | 未限幅时偶发混入超长高帧率视频，瞬间推高注意力显存并导致训练中途 OOM 中断 |

---

<a name="sec-2"></a>

## 2. `modelscope/ms-swift` 核心源码逐行解剖与训练配方（`[A-一手源码核验]`）

本节所有源码路径、类名、环境变量与 CLI 参数均逐行核验自上游 [`modelscope/ms-swift`](https://github.com/modelscope/ms-swift)（Apache-2.0；行号对应本地审计快照）。框架将音频与全模态模型统一注册在 `swift/model/models/` 与 `swift/template/templates/` 两层抽象中，使同一套 `swift sft`、`megatron sft` 与 `swift rlhf` 命令行能够直接驱动多代音频及全模态主干（完整 8 大家族注册表后置在 §5.1 供按需查阅）。

<a name="sec-2-1"></a>

### 2.1 `grpo_algorithm.py` 奖励路由与组内优势源码解剖（`[A-一手源码核验]`）

除 §2.4 逐行剖析的 `swift/model/models/qwen.py` 之外，理解音频强化学习最关键的另一份上游文件是 `swift/rl_core/grpo_algorithm.py`。它把批内在线生成的 `GRPOSample` 列表依次分派给同步规则器、异步协程或神经网络奖励模型，拼出 `[N, n_funcs]` 奖励矩阵并计算组内相对优势（对应 Layer-1 [`ch10/core/grpo_dpo_diffro_toy.py`](../../ch10/core/grpo_dpo_diffro_toy.py)）：

```python
# 源码解剖：ms-swift/swift/rl_core/grpo_algorithm.py (compute_rewards_per_func & group advantage)
# 对应 Layer-1 纯 NumPy 核：ch10/core/grpo_dpo_diffro_toy.py
def grpo_advantage_anatomy(samples, reward_funcs, reward_weights, group_size: int):
    # 1) 奖励矩阵拼装：N = B * G 条候选回复，每个奖励函数返回长度 N 的分数向量
    n_samples = len(samples)
    rewards_per_func = torch.zeros((n_samples, len(reward_funcs)))  # [N, n_funcs]
    for col, fn in enumerate(reward_funcs):
        rewards_per_func[:, col] = torch.tensor(fn(samples))        # 支持规则、协程或 RM 插件

    # 2) 加权求和得到每条回复的标量总奖励，并按组大小 G 重排为 [B, G]
    total_rewards = (rewards_per_func * reward_weights).sum(dim=-1).view(-1, group_size)

    # 3) 组内归一化优势：这就是“零方差坍塌”的数学来源！
    #    当同一提示的 G 条回复全对或全错时，std == 0 -> advantages 全为 0 -> 策略梯度彻底消失
    mean_r = total_rewards.mean(dim=1, keepdim=True)                # [B, 1]
    std_r = total_rewards.std(dim=1, keepdim=True)                  # [B, 1]
    advantages = (total_rewards - mean_r) / (std_r + 1e-4)          # Dr. GRPO 改为不除以 std_r
    return advantages.view(-1)                                      # [N]
```

看懂这 15 行源码，也就看懂了后文 §2.6 中 **DAPO**（动态过滤 `std == 0` 的全对/全错组）与 **Dr. GRPO**（去掉 `std_r` 除数偏置）的底层动机。

<a name="sec-2-2"></a>

### 2.2 现代单卡 Audio / Omni LoRA 微调配方（`[A-一手源码核验]` / `[C-隔离环境复现配方]`）

通过 §1.1 的 3 样本预检后，可直接在 **Env A（`transformers>=4.50`）** 中以 Apache-2.0 商业洁净 checkpoint 启动全量单卡微调：纯语音转写与领域热词适配首选 **`Qwen3-ASR-1.7B`**（1×16～24 GiB）；多模态理解与音频指令微调首选 **`Qwen2.5-Omni-7B` Thinker** 并前置 `ENABLE_AUDIO_OUTPUT=0`（跳过 Talker 加载，单张 24～48 GiB GPU 稳定收敛）：

```bash
# 选项 1：Qwen3-ASR-1.7B 单卡领域 ASR LoRA（1 * 16-24 GiB）
CUDA_VISIBLE_DEVICES=0 \
swift sft \
    --model Qwen/Qwen3-ASR-1.7B \
    --dataset 'speech_asr/speech_asr_aishell1_trainsets:validation#20000' \
    --load_from_cache_file true \
    --split_dataset_ratio 0.01 \
    --tuner_type lora --torch_dtype bfloat16 \
    --lora_rank 8 --lora_alpha 32 --target_modules all-linear \
    --num_train_epochs 1 --per_device_train_batch_size 2 --gradient_accumulation_steps 8 \
    --learning_rate 1e-4 --warmup_ratio 0.05 --max_length 2048 \
    --output_dir output/qwen3_asr_lora

# 选项 2：Qwen2.5-Omni-7B Thinker 单卡音频/多模态 LoRA（1 * 24-48 GiB）
# 混入 5000 条纯文本指令回放（rho_txt ≈ 0.33）防语音税遗忘
# 冻结视觉塔与对齐器，聚焦语言主干多模态指令适配
# 核对参数：--model, --dataset × 2 inputs, --freeze_vit, --freeze_aligner, --output_dir
CUDA_VISIBLE_DEVICES=0 \
ENABLE_AUDIO_OUTPUT=0 \
swift sft \
    --model Qwen/Qwen2.5-Omni-7B \
    --dataset 'speech_asr/speech_asr_aishell1_trainsets:validation#10000' \
              'AI-ModelScope/alpaca-gpt4-data-zh#5000' \
    --tuner_type lora --torch_dtype bfloat16 \
    --per_device_train_batch_size 1 --gradient_accumulation_steps 16 \
    --learning_rate 1e-4 --lora_rank 8 --lora_alpha 32 --target_modules all-linear \
    --freeze_vit true --freeze_aligner true --max_length 2048 \
    --output_dir output/qwen25_omni_thinker_1gpu_lora
```

> **旧版 `Qwen2-Audio-7B-Instruct` 兼容注记**：若须复现 `examples/train/multimodal/audio.sh`，请先激活 **Env A-Legacy（`transformers==4.48.*`）**，将 `--model` 设为 `Qwen/Qwen2-Audio-7B-Instruct` 并移除 `ENABLE_AUDIO_OUTPUT=0` 即可，避免与 `transformers>=4.50` 主环境混装。

自定义音频指令微调数据集统一采用 JSONL 格式，消息正文中以 `<audio>` 占位符标示音频插入位置，并在同级 `audios` 字段中按顺序填入音频绝对路径。微调阶段若需在保留通用文本能力的同时适配新声学域，可将 `freeze_aligner` 设为 `false` 并保持 30%～50% 纯文本指令回放样本。

```json
{"messages": [{"role": "user", "content": "<audio>请转写这段语音并判断说话人情绪。"}, {"role": "assistant", "content": "转写：航班又延误两小时了。\n情绪：愤怒"}], "audios": ["/data/wavs/clip_001.wav"]}
```

<a name="sec-2-3"></a>

### 2.3 四模态 Omni DeepSpeed ZeRO-2 联合微调配方（`[A-一手源码核验]`）

当同一批次同时混入文本、图像、音频与视频四类样本时，视觉帧数与分辨率上限会直接决定激活显存峰值。核验 `examples/train/multimodal/omni/sft.sh` 可见，官方 4×35 GiB 标准配方通过环境变量显式收紧 `VIDEO_MAX_PIXELS`、`FPS_MAX_FRAMES` 与 `MAX_PIXELS`，并配合 `--deepspeed zero2` 完成四模态联训：

```bash
# 源码位置：ms-swift/examples/train/multimodal/omni/sft.sh（4 * 35 GiB）
nproc_per_node=4

# [1] 视觉/视频显存限幅与并行环境变量（切至 ZeRO-3 须改为 ENABLE_AUDIO_OUTPUT=0，见 §2.4）
# [2] 四模态均衡混训：文本 + OCR 图像 + 语音 ASR + 视频对话
# [3] LoRA 参数配置与视觉/对齐器冻结策略
# [4] 有效全局 batch size = 1 * 4 * (16 / 4) = 16
# [5] 评估、保存与 ZeRO-2 调度
# 核对参数：--dataset, --gradient_accumulation_steps, --deepspeed zero2, --output_dir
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
    --load_from_cache_file true --split_dataset_ratio 0.01 \
    --tuner_type lora --torch_dtype bfloat16 \
    --lora_rank 8 --lora_alpha 32 --target_modules all-linear \
    --freeze_vit true --freeze_aligner true \
    --num_train_epochs 1 --per_device_train_batch_size 1 --per_device_eval_batch_size 1 \
    --gradient_accumulation_steps $(expr 16 / $nproc_per_node) \
    --learning_rate 1e-4 --warmup_ratio 0.05 --max_length 2048 \
    --eval_steps 50 --save_steps 50 --save_total_limit 2 --logging_steps 5 \
    --dataloader_num_workers 4 --deepspeed zero2 \
    --output_dir output/qwen25_omni_4mod
```

同仓库还提供两项直接复用的配套脚本：一是 `examples/train/packing/qwen2_5_omni.sh`，在四模态短样本居多时开启序列打包以减少填充算力浪费；二是 `examples/export/quantize/omni/gptq.sh`，用于在微调完成后对 Thinker 主干执行 GPTQ 量化导出，同时保持前端与声码器精度不被破坏。

<a name="sec-2-4"></a>

### 2.4 DeepSpeed ZeRO-3 `ENABLE_AUDIO_OUTPUT=0` 陷阱逐行机理剖析（`[A-一手源码核验]`）

在 `examples/train/multimodal/omni/sft.sh` 第 5 行与 `docs/source/Instruction/Command-line-parameters.md` 第 890 行中，官方反复提示：**使用 DeepSpeed ZeRO-3 训练 Qwen2.5-Omni 或 Qwen3-Omni 时，必须设置 `ENABLE_AUDIO_OUTPUT=0`（或 `False`）**。许多工程师在多卡微调时忽略此标志，直接遭遇死锁、梯度同步超时或 `AssertionError`。

逐行核验 `swift/model/models/qwen.py` 与 `swift/model/utils.py`，其底层触发链路十分清晰（本节可作为阅读开源训练框架源码的标准范例）：

1. **配置加载期实例化 Talker（`qwen.py` L1654–L1660 与 L1861–L1867）**：`Qwen2_5OmniLoader.get_config()` 与 `Qwen3OmniLoader.get_config()` 均通过 `get_env_args('ENABLE_AUDIO_OUTPUT', bool, None)` 读取环境变量。若未显式设为 `0`，则沿用 checkpoint `config.json` 中默认的 `enable_audio_output = True`，导致 `from_pretrained()` 将 `model.thinker`、`model.talker` 与 `model.token2wav` 全部实例化进计算图。
2. **前向传播定向劫持至 Thinker（`qwen.py` L1667、L1876 与 `use_submodel_func`）**：加载完成后，两类 Loader 立即调用 `swift/model/utils.py` 中的 `use_submodel_func(base_model, 'thinker')`，把顶层模型的 `forward`、`generate`、`get_input_embeddings` 与 `gradient_checkpointing_enable` 全部重写为直接转发给 `base_model.thinker`。因此，整个 SFT 训练步只会经过 `thinker` 及其音视频编码塔，`talker` 与 `token2wav` 参数从未参与前向和反向传播。
3. **ZeRO-2 静默容忍 vs. ZeRO-3 分片钩子死锁**：在 **DeepSpeed ZeRO-2** 下，模型参数本身不跨卡切分，未参与前向的 `talker` 参数只多占一份静态显存，不会阻断梯度归约；但在 **DeepSpeed ZeRO-3** 下，引擎初始化阶段会对模块树中所有已注册子模块安装参数分片与前向/反向 `all-gather` 生命周期钩子。由于 `talker` 参数既被 ZeRO-3 切分纳管，又被 `use_submodel_func` 永久绕过，极易在参数收集计数、混合精度 checkpoint 保存或跨 rank 同步屏障处触发状态不一致与通信卡死，同时白白消耗大量分片显存。

![多模态后训练、RL 分布式拓扑与 ZeRO-3 跨卡死锁红线](../../../../figures/svg/svg_arch_hb03_msswift_verlomni_zero_topology.svg)

结合上图三栏可直接对照全模态训练与分布式 RL 的进程拓扑：左栏展示 `ms-swift` SFT/LoRA 冻结感知前端、仅激活 Thinker 反传并在建图期跳过 Talker，导出后再将原基座 `talker.*` 与 `token2wav.*` 分片回拼；右栏展示 `verl-omni` HybridFlow 将 FSDP/Megatron 策略训练群与 `vllm-omni` 异步 Rollout 采样群解耦，每步经权重同步通道对接多维裁判；底栏直观标出 ZeRO-2 安全通行与 ZeRO-3 分片钩子在未前向分支处撞墙死锁的分界。

> **失效红线**：在 DeepSpeed ZeRO-3 或 Megatron-Core 下微调 Qwen-Omni 若漏配 `ENABLE_AUDIO_OUTPUT=0`，会在首步参数收集或保存检查点时触发跨卡死锁；合并权重后若未按 [手册 07 · 营 3](07_capstone_voice_agent_and_omni_sft.md#ws-03) 回拼 `talker.*` 与 `token2wav.*` 分片，上线 `vllm serve --omni` 会直接报缺塔崩溃。

```python
# 关键核验片段：ms-swift/swift/model/models/qwen.py (L1861-L1881, Qwen3OmniLoader)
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
- **若确实要端到端微调 Talker 语音生成**：不应在 `use_submodel_func(base_model, 'thinker')` 路径下开启 ZeRO-3，而应采用解耦两阶段训练，先训 Thinker 再冻结并用专用脚本对齐 Talker 语音 token（见手册 04 中 `Gander` 的 Stage 1 / Stage 2 分离设计）。

<a name="sec-2-5"></a>

### 2.5 Qwen3-Omni-30B-A3B MoE 的三种并行配方（`[A-一手源码核验]`）

面对 `Qwen3-Omni-30B-A3B-Instruct` 这类 30.5B Thinker（完整包约 35.3B、3.3B 激活）的稀疏专家全模态模型，`ms-swift` 提供了从 Transformers 到 Megatron-Core 的三级阶梯配方，且在 `examples/ascend/train/qwen3_omni/` 中同步收录了昇腾 NPU 适配脚本：

- **阶梯一（Transformers + Packing，2×48 GiB）**：`examples/models/qwen3_omni/transformers.sh`，开启 `--packing true --attn_impl flash_attn --gradient_checkpointing true`，适合中小规模指令验证。
- **阶梯二（Transformers + ZeRO-3 + Grouped MM，2×60 GiB）**：`examples/models/qwen3_omni/zero3.sh`，核心在于引入 `--experts_impl grouped_mm --padding_free true --deepspeed zero3`，把稀疏专家路由矩阵乘合并为单次分组 GEMM，避免逐专家小核启动开销（实战启动时建议同步显式附加 `ENABLE_AUDIO_OUTPUT=0`）。
- **阶梯三（Megatron-Core 专家并行 `EP=2`，2×50 GiB）**：`examples/megatron/multimodal/omni/moe.sh`，在长序列高吞吐场景下综合效率最高，核心 CLI 如下：

```bash
# 源码位置：ms-swift/examples/megatron/multimodal/omni/moe.sh（2 * 50 GiB）
# [1] 显存碎片防护、跳过 Talker 与视觉 token 上限
# [2] 多模态数据与 LoRA 冻结策略
# [3] Megatron MoE 四大核心加速与负载均衡开关
# [4] 全层重计算与融合交叉熵消除大词表 logits 峰值
# 核对参数：--dataset, --expert_model_parallel_size 2, --recompute_method, --output_dir
PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True' \
ENABLE_AUDIO_OUTPUT=0 \
NPROC_PER_NODE=2 \
IMAGE_MAX_TOKEN_NUM=1024 \
VIDEO_MAX_TOKEN_NUM=128 \
FPS_MAX_FRAMES=12 \
CUDA_VISIBLE_DEVICES=0,1 \
megatron sft \
    --model Qwen/Qwen3-Omni-30B-A3B-Instruct \
    --save_safetensors true --merge_lora false \
    --dataset 'AI-ModelScope/alpaca-gpt4-data-zh#10000' \
              'AI-ModelScope/LaTeX_OCR:human_handwrite#5000' \
              'speech_asr/speech_asr_aishell1_trainsets:validation#5000' \
    --load_from_cache_file true --split_dataset_ratio 0.01 \
    --tuner_type lora --lora_rank 8 --lora_alpha 32 --target_modules all-linear \
    --freeze_llm false --freeze_vit true --freeze_aligner true \
    --sequence_parallel true --packing true \
    --expert_model_parallel_size 2 \
    --moe_permute_fusion true \
    --moe_grouped_gemm true \
    --moe_shared_expert_overlap true \
    --moe_aux_loss_coeff 1e-3 \
    --micro_batch_size 1 --global_batch_size 4 \
    --recompute_granularity full --recompute_method uniform --recompute_num_layers 1 \
    --finetune true --cross_entropy_loss_fusion true \
    --lr 1e-4 --lr_warmup_fraction 0.05 --min_lr 1e-5 --num_train_epochs 1 \
    --eval_steps 100 --save_steps 100 --max_length 4096 \
    --dataloader_num_workers 8 --dataset_num_proc 8 \
    --output_dir megatron_output/Qwen3-Omni-30B-A3B-Instruct
```

该配方有四个面向 MoE 全模态的精细开关：`--moe_permute_fusion true` 与 `--moe_grouped_gemm true` 融合 token 重排和分组专家乘加；`--moe_shared_expert_overlap true` 把共享专家计算与跨卡专家通信重叠掩盖；`--moe_aux_loss_coeff 1e-3` 防止音频 token 全部塌缩进少数专家导致负载失衡；`--cross_entropy_loss_fusion true` 消除大词表 `logits` 显存尖峰。

扩卡改参时还须遵守 Megatron-Core 并行约束：总进程数必须满足 `WORLD_SIZE == DP * PP * TP` 且与专家并行度 `EP` 整除对齐；`--sequence_parallel true` 仅在 `TP > 1` 时生效，在单路 `TP=1` 下会被忽略或直接报错；当音频或音视频序列超过 8k token 时，须显式开启 `--context_parallel_size` 分摊长上下文激活显存。

<a name="sec-2-6"></a>

### 2.6 Omni GRPO、GSPO、DAPO/SAPO/CISPO 与 2026 后 RLVR 配方（`[A-一手源码核验]` / `[B-官方文档与论文]`）

核验 `swift/rl_core/grpo_algorithm.py`、`swift/rlhf_trainers/grpo_trainer.py`、`swift/megatron/trainers/grpo_trainer.py` 与 `swift/ray/megatron/grpo_trainer.py`，`ms-swift` 已将在线强化学习从单机扩展到 Megatron 与 Ray 架构，原生覆盖 **GRPO**、**GSPO**、**DAPO**、**Dr. GRPO**、**SAPO**、**CISPO**、**RLOO** 与 **REINFORCE++** 等策略族。

#### 配方 A：Qwen2.5-Omni-7B 多模态 GRPO（4×50 GiB，ZeRO-2）

```bash
# 源码位置：ms-swift/examples/train/grpo/qwen2_5_omni/grpo.sh（4 * 50 GiB）
# [1] 外部奖励插件与权重（准确率 1.0 + 格式校验 0.5）
# [2] LoRA 适配器与低学习率（RL 阶段通常为 SFT 的 1/10）
# [3] 组采样参数：每条提示采样 G=8 路长回复，温度 1.0 鼓励探索
# 核对参数：--reward_funcs, --external_plugins, --num_generations 8, --output_dir
MAX_PIXELS=1003520 NPROC_PER_NODE=4 ENABLE_AUDIO_OUTPUT=1 CUDA_VISIBLE_DEVICES=0,1,2,3 \
swift rlhf \
    --rlhf_type grpo --model Qwen/Qwen2.5-Omni-7B \
    --reward_funcs external_r1v_acc format --reward_weights 1 0.5 \
    --external_plugins examples/train/grpo/plugin/plugin.py \
    --dataset lmms-lab/multimodal-open-r1-8k-verified#1000 --load_from_cache_file true \
    --tuner_type lora --lora_rank 8 --lora_alpha 32 --target_modules all-linear \
    --torch_dtype bfloat16 --learning_rate 1e-5 --num_train_epochs 1 \
    --per_device_train_batch_size 2 --per_device_eval_batch_size 2 --gradient_accumulation_steps 1 \
    --max_length 8192 --max_completion_length 2048 \
    --num_generations 8 --temperature 1.0 --top_p 0.99 --top_k 50 \
    --system 'examples/train/grpo/prompt.txt' \
    --deepspeed zero2 --log_completions true --output_dir output/qwen25_omni_grpo
```

> **组采样整除与显存陷阱**：启动 GRPO 时，全局微批总量 `NPROC_PER_NODE * per_device_train_batch_size` 必须能被 `--num_generations 8` 整除——上例 `4 * 2 = 8` 每步仅对应 1 条独立提示，若缩减至 1 卡或 2 卡而未同步调高单卡样本数或梯度累积步数会直接报错。此外，纯文本输出的推理类 GRPO 若仍保留 `ENABLE_AUDIO_OUTPUT=1`，ZeRO-2 下每卡会白白多占约 `4～6 GiB` Talker 显存。

#### 配方 B：一句话看懂 GRPO 家族演进与策略开关对照（`[A-一手源码核验]` / `[B-官方文档与论文]`）

初学者看到 6 个缩写连珠炮般出现容易发怵。其实它们全部源自标准 GRPO 在语音与 MoE 上暴露出的**三个具体现象**，每个改进算法只改了目标函数里的**一小块**：

1. **现象 1（MoE 路由抖动致 token 级比率乘积爆炸）**：路由微抖叠加长序列放大方差 → 改用 **GSPO**（序列级几何平均）或 **SAPO**（温度可控软门控），机理与门控曲线详见 [`fig151`](../../../../figures/fig151_concept_grpo_vs_gspo_moe_routing.png) 与 [`fig158`](../../../../figures/fig158_ch10_rl_gate_dapo_sapo_cispo.png)。
2. **现象 2（全对/全错组 $\sigma_r = 0$ 梯度归零与长回复偏置）**：同组奖励退化为常数并诱发冗余扩写 → 改用 **DAPO**（动态重采样 + Clip-Higher + `token-mean`），零方差坍塌定量曲线见 [`fig56`](../../../../figures/fig56_ch11_grpo_zero_variance_collapse.png) 与 [`fig158`](../../../../figures/fig158_ch10_rl_gate_dapo_sapo_cispo.png)。
3. **现象 3（除数偏置稀释难题与硬裁剪扼杀反思 token）**：长度与标准差归一化扭曲梯度权重 → 改用 **Dr. GRPO**（去长度与标准差除数偏置）或 **CISPO**（直接裁剪重要性权重），门控对比与偏好基线见 [`fig158`](../../../../figures/fig158_ch10_rl_gate_dapo_sapo_cispo.png) 与 [`fig157`](../../../../figures/fig157_ch10_dpo_duration_bias_simpo_kto.png)。

下表列出各算法在 `ms-swift`、`verl` 与 `TRL` 中的精确配置开关；完整音频 RL 谱系图见 [`fig123`](../../../../figures/fig123_concept_audio_rl_taxonomy.png)，数学推导见正文 [第 25 章](../../../../chapters/27_audio-online-rl-optimizers-engines.md) 与 [第 26 章](../../../../chapters/28_audio-online-rl-grounding-mgrd-selfsup.md) 及 [附录 C §C.1](../../../../chapters/66_appendix-proofs-derivation.md#sec-c-1)：

| 策略算法与出处 | 核心机制修正 | `ms-swift` / `verl` / `TRL` 关键配置开关 | 适用语音/全模态场景 |
| :--- | :--- | :--- | :--- |
| **GSPO**<br>`arXiv:2507.18071` | 序列级几何平均重要性比率 $s_j(\theta)$ + 收窄非对称裁剪 | `--importance_sampling_level sequence --epsilon 3e-4 --epsilon_high 4e-4 --beta 0.0 --steps_per_generation 32` | 30B+ MoE 全模态长思维链 RL，抑制路由抖动方差 |
| **DAPO**<br>`arXiv:2503.14476` | **Clip-Higher** + **动态重采样**（剔除全对/全错组）+ **token 级策略损失** + 过长截断软惩罚 | `verl`：`algorithm.filter_groups.enable=True` + `clip_ratio_high=0.28` + `loss_agg_mode=token-mean` | 根治 GRPO 零方差坍塌与长音视频回复长度偏置 |
| **Dr. GRPO**<br>`arXiv:2503.20783` | 去除长度归一化与组标准差除数偏置，避免难题被稀释 | `TRL` `GRPOConfig(loss_type="dr_grpo", scale_rewards=False)` | 短音频感知题与长推理题混训的均衡梯度 |
| **SAPO**<br>`arXiv:2511.20347` | 以温度可控软门控取代硬裁剪，平滑压制离群比率 | `ms-swift` `--loss_type sapo`（配合 colocate vLLM `sleep_level=1`） | MoE 稀疏专家策略更新的平滑稳定替代 |
| **CISPO**<br>`arXiv:2506.13585` | 直接裁剪重要性采样权重而非目标比率，保护罕见反思 token 梯度 | 自定义或 `verl` IS-weight clip 钩子（保留低频推理 token 梯度） | 多步声学推理与复杂跨模态工具调用纠错 |

> **为什么 GSPO 的裁剪阈值比 PPO/DAPO 窄 500 倍？** GSPO 裁剪的对象是按序列长度归一化的几何平均比率 $s_j(\theta) = \exp(\frac{1}{|y_j|}\sum_t \log r_{j,t})$：在 1,000 token 的长思维链上，单步平均对数比率偏移 `3e-4` 就等价于整条序列概率偏移约 `1.35×`；若沿用 PPO 的 `0.2`，裁剪门槛将完全失灵并迅速拖垮 MoE 路由训练。

#### 配方 C：连续流匹配 RL、少步蒸馏协同与 2026 后 RLVR 范式转向（`[B-官方文档与论文]`）

除离散 token 自回归外，2025–2026 音频后训练还形成了三条关键技术路线（完整原理见正文第 24～26 章 `§26.5`）：

- **音频原生连续流匹配与扩散 RL——`FlowTTS-GRPO`（`arXiv:2606.23190`，Interspeech 2026）与 `DiffusionNFT`（`arXiv:2509.16117`，ICLR 2026 Oral）**：`FlowTTS-GRPO` 将确定性流匹配 ODE 改写为边际等价的反向随机 SDE，借高斯探索噪声获得闭式步级对数似然，直接对接外部不可微 WER / `SIM-o` 组优势；`DiffusionNFT` 则跳过反向 SDE 撒噪，直接在前向速度监督目标上执行正拉负推隐式微调，高频擦音保真度更高且天然兼容少步蒸馏。
- **跨模态流匹配先驱与早期语音探索——`Flow-GRPO`（`arXiv:2505.05470`）、`DanceGRPO`（`arXiv:2505.07818`）与 `F5R-TTS`（`arXiv:2504.02407`）**：前两者最初在文生图与视频领域建立 ODE→SDE 策略梯度桥接，`F5R-TTS` 较早探索了 Rectified Flow 语音合成的强化学习对齐；音频生产落地建议优先采用上述音频原生路线并配套声学护栏。
- **少步分布匹配蒸馏 + 直接指标 RL——`DMOSpeech`（`arXiv:2410.11097`）与 `DMOSpeech 2`（`arXiv:2507.14988`）**：先以 `DMD2` 分布匹配将多步扩散 TTS 压至 2～4 步，再叠加直接指标优化与 GRPO 时长策略，兼顾低步数延迟与超越教师的自然度。
- **后 RLVR 反思与 Rubric 生成式奖励音频 RLHF**：`Omni-R1`（`arXiv:2505.09439`）的消融显示纯文本 GRPO 即可撬动可观音频刷分，警示纯规则指标存在文本捷径；**`Step-Audio-R1.5`**（`arXiv:2604.25719`，32B 权重闭源，区别于双脑流式的 `Step-Audio-R1.1`）进一步揭示**“可验证奖励陷阱”**——纯 RLVR 易把对话模型压扁为丧失韵律与共情的“答题机”，转而以 **Rubric 生成式奖励模型**执行音频 **RLHF**，8 项均分 `77.97`，含 `Big Bench Audio 98.30`、`MMSU 79.03`、`MMAU 77.90` 与 `Audio MC 41.15`。配套的 **`StepAudio 2.5`**（`arXiv:2605.23463`）在统一 ASR/TTS/实时对话中结合任务定制 RLHF 与可验证多 token 预测；**`Qwen3.5-Omni`**（`arXiv:2604.15804`）则以 **ARIA** 自适应速率交错对齐稳定流式语音生成。

---

<a name="sec-3"></a>

## 3. 分布式多模态 RL：`verl` 与 `verl-omni` 配方（`[B-官方文档与论文]` / `[C-隔离环境复现配方]`）

当强化学习步入 30B+ MoE 规模或多节点音视频长序列采样时，Rollout 生成往往占据 70% 以上的端到端墙钟时间。字节跳动开源的 `verl-project/verl`（原 `volcengine/verl`，Apache-2.0）及其官方全模态扩展 `verl-project/verl-omni`（Apache-2.0）通过 HybridFlow 架构将 FSDP/Megatron 训练进程与 `vllm-omni` 异步推理进程解耦，成为大规模 Omni RLVR 的主力引擎。

<a name="sec-3-1"></a>

### 3.1 `verl-omni` 驱动 Qwen3-Omni Thinker GRPO/GSPO 配方（`[C-隔离环境复现配方]`）

使用 `verl-omni` 前必须导出 `VERL_USE_EXTERNAL_MODULES=verl_omni`，以便框架在启动期动态注册全模态数据整理器与 `vllm_omni` Rollout 后端。仓库内置了预置配方 `examples/gspo_trainer/qwen3_omni/run_qwen3_omni_thinker_gspo_lora_avqa_v1.sh`，最小通用启动命令（带分组注释）如下：

```bash
export VERL_USE_EXTERNAL_MODULES=verl_omni

# [1] 音视频多模态 Parquet 训练与验证分片
# [2] Actor 采用 FSDP 分片训练，Rollout 交给双卡 TP=2 的 vllm_omni 异步采样
# [3] 策略估计器与去 KL 惩罚（释放参考权重开销并减少探索束缚）
# 核对参数：data.train_files, data.val_files, algorithm.adv_estimator, trainer.default_local_dir
python3 -m verl_omni.trainer.main_omni \
  --config-name=omni_trainer \
  data.train_files="$HOME/data/avqa_r1/train.parquet" \
  data.val_files="$HOME/data/avqa_r1/test.parquet" \
  actor_rollout_ref.model.path="Qwen/Qwen3-Omni-30B-A3B-Instruct" \
  actor_rollout_ref.actor.strategy=fsdp \
  actor_rollout_ref.actor.ppo_mini_batch_size=16 \
  actor_rollout_ref.rollout.name=vllm_omni \
  actor_rollout_ref.rollout.tensor_parallel_size=2 \
  algorithm.adv_estimator=grpo \
  algorithm.use_kl_in_reward=False \
  reward.reward_manager.source=register \
  reward.reward_manager.name=naive \
  trainer.total_training_steps=100 \
  trainer.default_local_dir="./checkpoints/qwen3_omni_rlvr"
```

<a name="sec-3-2"></a>

### 3.2 面向音频任务的“RLVR + 生成式 Rubric RLHF”混合奖励插件（`[B-官方文档与论文]`）

正文 [第 26 章](../../../../chapters/28_audio-online-rl-grounding-mgrd-selfsup.md)（并衔接 [第 15 章](../../../../chapters/26_acoustic-reasoning-tools-long-memory.md) 声学推理基线）指出，音频推理模型若仅靠粗放规则奖励容易触发“文本代理倒置扩展”（`Step-Audio-R1` `arXiv:2511.15848`）与“可验证奖励陷阱”（`Step-Audio-R1.5` `arXiv:2604.25719`）。音频偏好/RL 谱系、时长偏置与 DuplexPO/MGRD 关键窗口机理详见 [`fig123`](../../../../figures/fig123_concept_audio_rl_taxonomy.png)、[`fig124`](../../../../figures/fig124_concept_duplexpo_mgrd_windows.png)、[`fig157`](../../../../figures/fig157_ch10_dpo_duration_bias_simpo_kto.png) 与 [`fig158`](../../../../figures/fig158_ch10_rl_gate_dapo_sapo_cispo.png)。在 `ms-swift` `--external_plugins` 或 `verl-omni` `reward_manager` 中，建议按**三元协同原则**组合可验证规则信号、Rubric 生成式裁判与可微声学奖励（`DiffRO`）：

| 任务类别 | 主可验证准确率奖励 $R_{\mathrm{acc}}$ | 辅助格式 / 生成式 Rubric 裁判 | 工程防作弊要点 |
| :--- | :--- | :--- | :--- |
| **ASR / 语码转换转写** | $\max(0, 1 - \mathrm{WER}(y, y^*))$ 或 $\mathbb{I}[\mathrm{WER} < \tau]$ | 语种脚本一致性惩罚 + `StepAudio 2.5` 可验证 MTP 约束 | 统一文本归一化规则，避免标点差异引发虚假梯度 |
| **声音事件定位（SED）** | 时间区间交并比 $\mathrm{tIoU}([t_s, t_e], [t_s^*, t_e^*])$ | 事件集合 F1 + 严格 JSON 时间戳解析校验 | 毫秒级边界无法靠语言先验蒙对，强迫模型锚定声学帧 |
| **多选题与开放式音频对话** | 客观题精确匹配 + **Rubric 生成式 RM**（韵律/共情/多轮连贯） | `<think>...</think><answer>...</answer>` + 长度惩罚 | 平衡分析准确度与自然口语交互，避开“答题机”退化 |
| **零样本 TTS 与表达力** | 冻结 ASR WER + WavLM `SIM-o` + UTMOS / SER | 非言语发声 `NV-CER` 与时长异常惩罚 | 离散 token 优先用 `DiffRO` 可微直通梯度；连续流模型优先对接音频原生 `FlowTTS-GRPO` / `DiffusionNFT` / `DMOSpeech 2` |
| **全双工轮次控制（DuplexPO）** | 仅在动态关键窗口计算因子化对话奖励 `FCDR` | 分离“何时说/退让”与“说什么”两条奖励轴 | 防止模型靠一直沉默刷低误打断率，或靠强行抢话刷高信息量 |

下方插件骨架无需 GPU 即可在纯 Python 环境中直接执行验收（附 `__main__` 样例对照）：

```python
# 最小音频时序定位 + 格式校验 RLVR 插件骨架（兼容 ms-swift / verl-omni，纯 CPU 可运行）
import re


def compute_tiou(pred_span: tuple[float, float], gold_span: tuple[float, float]) -> float:
    ps, pe = pred_span
    gs, ge = gold_span
    if pe <= ps or ge <= gs:
        return 0.0  # 拒绝倒序区间 [2.8, 1.2] 被静默翻转后拿到满分
    inter = max(0.0, min(pe, ge) - max(ps, gs))
    union = max(pe, ge) - min(ps, gs)
    return inter / union if union > 1e-6 else 0.0


def audio_temporal_rlvr_reward(completion: str, gold_span: tuple[float, float]) -> float:
    fmt_ok = bool(re.fullmatch(r"\s*<think>.*?</think>\s*<answer>.*?</answer>\s*", completion, re.S))
    ans_match = re.search(r"<answer>\s*\[(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\]\s*</answer>", completion)
    tiou = compute_tiou((float(ans_match.group(1)), float(ans_match.group(2))), gold_span) if ans_match else 0.0
    # 教学骨架按字符数限长；生产多语插件应按实际 tokenizer 的 token 数限长，避免英文早于中文约 3 倍触罚
    think_match = re.search(r"<think>(.*?)</think>", completion, re.S)
    len_pen = 0.1 if (think_match and len(think_match.group(1)) > 1600) else 0.0
    return 1.0 * tiou + 0.2 * float(fmt_ok) - len_pen


if __name__ == "__main__":
    gold = (1.20, 2.80)
    good = "<think>在 1.2s 附近出现高频犬吠突发能量。</think><answer>[1.25, 2.75]</answer>"
    bad_long = "<think>" + "推测" * 900 + "</think><answer>[0.0, 4.0]</answer>"
    print(f"good={audio_temporal_rlvr_reward(good, gold):.3f} | bad_long={audio_temporal_rlvr_reward(bad_long, gold):.3f}")
```

---

<a name="sec-4"></a>

## 4. 大规模音频数据工程：`Emilia-Pipe`、`Lhotse` 与 `varlen` 打包（`[B-官方文档与论文]` / `[C-隔离环境复现配方]`）

语音预训练的缩放律研究（Cuervo & Marxer `arXiv:2404.00685`）证实纯无文本语音 LM 的语言能力随算力扩展比文本 LLM 慢达 3 个数量级，而 `TWIST`（`arXiv:2305.13009`）与 `AudioPaLM`（`arXiv:2306.12925`）奠定了从预训练文本 LLM 初始化并融合语音词表的工程范式。关于比特惩罚缩放律（[`fig155`](../../../../figures/fig155_ch09_scaling_laws_bit_penalty.png)）、LSH 去重 S 曲线与合成数据退化（[`fig156`](../../../../figures/fig156_ch09_lsh_scurve_synthetic_collapse.png)）、Emilia 清洗漏斗（[`fig54`](../../../../figures/fig54_ch11_emilia_data_funnel.png)）及五阶段预训练全景（[`fig122`](../../../../figures/fig122_concept_five_stage_training.png)），统一由正文 [第 23 章](../../../../chapters/20_data-pipelines-scaling-omni-pretraining.md) 托管，本节聚焦可直接执行的 CLI 与加载器配方。

<a name="sec-4-1"></a>

### 4.1 `Emilia-Pipe` 清洗运行配方与 `Emilia-YODAS` 商用子集隔离（`[C-隔离环境复现配方]`）

Amphion 开源的 `Emilia-Pipe`（`arXiv:2407.05361`）源码位于 `open-mmlab/Amphion/tree/main/preprocessors/Emilia`（24 kHz 清洗），长对话演进版 `Emilia2`（`arXiv:2611.13614`，229k h）则剔除 `<24 kHz` 源并解码为 **44.1 kHz 单声道 float32**。

启动清洗或拉取公开分片时须区分三套许可：原始 `Emilia`（101k h）与 `Emilia2` 均为 **CC-BY-NC-4.0**，仅 `Emilia-Large` 中的 **`Emilia-YODAS` 子集**（`arXiv:2501.15907`，114k+ h，**CC-BY-4.0**）在隔离加载时满足商业洁净要求：

```bash
# 配方 1：运行 Emilia-Pipe 清洗自有授权或 CC0/CC-BY 原始音源（MIT 工具链）
git clone https://github.com/open-mmlab/Amphion.git ~/src/Amphion
cd ~/src/Amphion/preprocessors/Emilia
# config.json 关键质检门槛：sample_rate=24000, min_dur=3.0, max_dur=30.0, dnsmos_ovrl>=3.0
python main.py \
  --config_path config.json \
  --batch_size 16 \
  --compute_type float16 \
  --whisper_arch medium \
  --threads 8

# 配方 2：商业模型仅拉取 Emilia-YODAS（CC-BY-4.0），禁止混入原版 Emilia（CC-BY-NC-4.0）
python3 -c '
from datasets import load_dataset
ds = load_dataset(
    "amphion/Emilia-Dataset",
    data_files={"train": "Emilia-YODAS/EN/*.tar"},  # 严格限定 CC-BY-4.0 子目录
    streaming=True,
)
print(next(iter(ds["train"])).keys())
'
```

<a name="sec-4-2"></a>

### 4.2 `Lhotse` 动态时长分桶、`WebDataset` 顺序分片与 `varlen` 序列打包（`[C-隔离环境复现配方]`）

先用一组 **3 条音频手算例**看懂为什么要放弃固定 `batch_size` 零填充。假设按 12.5 Hz 编码的同一批次内有 3 条音频，时长分别为 `3.2 s`、`4.0 s` 与 `28.8 s`（对应 `40`、`50` 与 `360` 个音频 token，总有效 token 仅 `450` 个）：

| 组装方式 | 送入 GPU 的张量形态与总 token 数 | 无效填充占比 | 跨样本注意力隔离方式 |
| :--- | :--- | :---: | :--- |
| **传统右填充（Padding）** | 全部补齐至最长样本 `360`，形态 `(3, 360)` 共 `1,080` token | **58.3%**（`630 / 1080` 空算） | 构造二维 `attention_mask` 屏蔽尾部 |
| **FlashAttention `varlen` 打包** | 首尾拼接为一维满载流 `(450,)`，配 `cu_seqlens = [0, 40, 90, 450]` | **0.0%**（零浪费） | 内核按 `cu_seqlens` 自动施加块对角因果掩码 |

生产级语音与全模态数据加载普遍采用三层协同基础设施：

- **顺序分片存储（`WebDataset` / `Lhotse Shar`）**：将数百万条短音频、转写 JSON 与说话人元数据打包为 256 MiB～1 GiB 连续 `.tar` 分片，通过对象存储或本地 NVMe 顺序流式读取，彻底消除随机寻道瓶颈。
- **时长感知动态分桶（`Lhotse` `DynamicCutSampler`）**：按音频时长排序分桶，以每批总时长上限 `max_duration`（如 180 s～300 s）取代固定 `batch_size`，把同批填充率压低至 5% 以下；同时原生支持分布式 rank 切分与可断点续训的状态化采样器。
- **无填充序列打包（FlashAttention-2 `varlen` / `cu_seqlens`）**：在 Stage 2 长上下文多模态预训练（8k～32k token）中，把多段独立的“音频 token + 文本 token”样本首尾拼接成满载序列，并施加块对角因果掩码（示意图见 [`fig148`](../../../../figures/fig148_concept_packing_block_diag_mask.png)），既杜绝跨样本注意力泄漏，又消除填充位计算。

```python
# 隔离环境最小配方：Lhotse Shar + DynamicCutSampler + FlashAttention varlen 边界组装
from lhotse import CutSet
from lhotse.dataset.sampling import DynamicCutSampler
import numpy as np


def build_lhotse_varlen_batch(shar_dir: str, max_duration: float = 180.0, token_hz: float = 12.5):
    cuts = CutSet.from_shar(in_dir=shar_dir, shuffle_shards=True)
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

> **变长打包位置编码重置红线**：除 `cu_seqlens` 外，送入 FlashAttention-2 变长核的每个分段都必须在 `cu_seqlens[k]` 边界把 `position_ids` 与 3D TMRoPE 时间戳显式归零重计；若直接沿整条拼接流递增位置索引，后段样本会继承前段位置偏移并污染跨片段注意力。

---

<a name="sec-5"></a>

## 5. 抗遗忘配置增量、多卡排障与全景生态入口

> **单一事实源直达**：`ms-swift` 全量模型注册表与九大开源训练框架（`TRL`、`OpenRLHF`、`ESPnet`、`SLAM-LLM`、`Amphion`、`WeNet`、`NeMo`、`LLaMA-Factory`、`Unsloth`）的四层许可横评已统一归口至交互式 **[全景生态看板（ecosystem.html）](../../../../site/ecosystem.html#tab-repos)**（由 [`SOURCES.lock.json`](../SOURCES.lock.json) Cat 4 与 [`reports/snapshots/2026-12.json`](../../../../reports/snapshots/2026-12.json) 自动渲染）及 **[HB-06](06_benchmarks_errata_and_licenses.md#sec-3-3)**。

<a name="sec-5-1"></a>

### 5.1 抗遗忘配置增量与多卡排障矩阵（`[C-隔离环境复现配方]`）

五大抗遗忘机制的理论推导（MoLoRA、SALMONN 激活调优、DiVA/DeSTA2.5 蒸馏、文本回放与 Thinker–Talker 解耦）详见正文 [第 23 章](../../../../chapters/20_data-pipelines-scaling-omni-pretraining.md) `§23.2`、[第 24 章](../../../../chapters/21_multimodal-sft-antiforget-offline-pref.md) `§24.1–24.2` 及多流 SFT 掩码图 [`fig166`](../../../../figures/fig166_concept_multistream_sft_mask_antiforget.png)。下表给出可直接套入命令行的配置差分与高频故障定位矩阵：

| 工程目标 | 对应机制与论文 | `ms-swift` / `TRL` / `OpenRLHF` 直接落地配置差分 |
| :--- | :--- | :--- |
| **零文本遗忘轻量适配** | MoLoRA（`2503.01743` / `2411.00774`） | `--tuner_type lora --freeze_llm true --freeze_vit true --freeze_aligner false`（或为音频分支挂载独立 `adapter_name="audio"`） |
| **全参数/LoRA 守住代码与数学** | 文本回放（`2404.00685` / `2305.13009`） | 在 `--dataset` 中按 30%～50% 比例混入纯文本指令回放分片，配合 `--packing true` 消除短句填充 |
| **修复短任务 SFT 泛化钝化** | Activation Tuning（`2310.13289`） | 推理采样阶段临时将 LoRA `lora_alpha / lora_rank` 缩至 0.5× 生成长回复，再低学习率微调约 12 步 |
| **保护语义空间免受声学梯度冲击** | Thinker–Talker 解耦（`Qwen3/3.5-Omni`） | 训练 Thinker 始终前置 `ENABLE_AUDIO_OUTPUT=0`；Talker 独立二阶段对齐（配合 `ARIA` 速率交错或 `Gander` 8:50 对齐） |
| **避开“可验证奖励陷阱”** | Rubric 音频 RLHF（`2604.25719` / `2605.23463`） | 在 `--reward_funcs` 中将规则准确分与外部生成式 Rubric 裁判（韵律/情绪/自然度）按加权组合，避免单一 WER/MCQ 刷分 |

| 故障现象 | 高概率根因 | 验证与定位动作 | 推荐工程修复 |
| :--- | :--- | :--- | :--- |
| **ZeRO-3 启动后卡死或保存报错** | Qwen-Omni 未设 `ENABLE_AUDIO_OUTPUT=0`，Talker 参数被分片但未前向 | 检查日志中是否加载 `talker` 模块与 `use_submodel_func` 路径 | 前置 `ENABLE_AUDIO_OUTPUT=0`；或退回 ZeRO-2 / 切至 Megatron `EP` |
| **导入模型报 `transformers` 属性错** | `Qwen2-Audio`（需 `4.48.*`）与 `Qwen3-ASR`/`Qwen3-Omni`（需 `>=4.50`）混装在同一环境 | 执行 `python -c "import transformers; print(transformers.__version__)"` | 按 §1.2 用 `uv venv` 拆分 Env A（`>=4.50`）与 Env A-Legacy（`4.48.*`） |
| **偶发 OOM 且显存随步数剧烈震荡** | 混入超长音频/高帧率视频未限幅，或未启用动态分桶与 packing | 统计批内音频最大秒数与视觉 token 数 | 限制 `FPS_MAX_FRAMES` 与 `VIDEO_MAX_PIXELS`，改用 `DynamicCutSampler` 或 `--packing true` |
| **MoE 音频 SFT / RL 损失突然发散** | 音频 token 路由集中到少数专家，或 token 级重要性比率方差爆炸 | 监控各层专家负载熵与最大 IS 比率 `max_ratio` | 开启 `--moe_aux_loss_coeff 1e-3`；RL 切至 **GSPO**、**SAPO**（`2511.20347`）或 **CISPO**（`2506.13585`） |
| **GRPO 奖励停滞且梯度趋近于零** | 同组 $G$ 条候选全对或全错，组内奖励标准差 $\sigma_r = 0$（零方差坍塌） | 记录每步 `zero_std_ratio` 指标 | 启用 **DAPO**（`2503.14476`）动态重采样与 Clip-Higher，或引入连续奖励（`tIoU`、`1 - WER`） |
| **音频 CoT 越长准确率反而越低或语调机械** | 触发倒置扩展（`2511.15848`）或可验证奖励陷阱（`2604.25719`） | 抽检 `<think>` 声学锚定细节，并盲听生成语音自然度 | 引入 **MGRD** 声学锚定数据 + 长度惩罚，并在对话任务引入 Rubric 生成式 RM 音频 RLHF |
| **微调后模型正常，但商用审核被拒** | 混入原版 `Emilia` / `Emilia2` / `WenetSpeech` / `AudioSkills-XL` 等 NC 语料或权重 | 核查训练清单与 `SOURCES.lock.json` 四层许可矩阵 | 仅用 Apache-2.0/MIT/CC-BY 基座，并用 `Emilia-Pipe` 重洗自有音源或严格隔离 `Emilia-YODAS`（CC-BY-4.0） |
| **LoRA 合并后 ASR/语音指令表现倒退** | 误改了音频编码器降采样率、缺失 `pad_token_id` 补丁或文本回放比例过低 | 对比微调前后在标准文本基准与音频基准的同步变化 | 固定 checkpoint 处理器版本（如 `qwen-omni-utils>=0.0.9`），并补足 30%～50% 纯文本回放 |

---

<a name="sec-6"></a>

## 6. 6 项多卡训练黑盒实操手册（`[B-官方文档与论文]` / `[C-隔离环境复现配方]`）

从单卡 `1×A800-80GB (sm_80)` 扩展至 `8×A800` 或多机集群运行 `Ch23–26` 预训练、多模态 SFT 与在线 RLVR 时，大量训练崩溃并非源于模型结构，而是卡在分片并行、超长音频序列切分、大词表交叉熵尖峰与跨卡断点续训六个底层黑盒。本节将这 6 项机理拆为可直接落地的配置与核验方程（理论推导详见 [第 23 章](../../../../chapters/20_data-pipelines-scaling-omni-pretraining.md) `§23.3` 与 [第 24 章](../../../../chapters/21_multimodal-sft-antiforget-offline-pref.md) `§24.4`）。

<a name="sec-6-1"></a>

### 6.1 项 1～2：`FSDP2 DTensor` 与 `ZeRO-2 / ZeRO-3` 分片显存及防死锁清单

在 BF16 混合精度加 FP32 AdamW 训练中，每个可训练参数占 `16 B`（`2 B` BF16 权重 + `2 B` BF16 梯度 + `4 B` FP32 主权重 + `8 B` FP32 一/二阶矩）。对总参数量 $P$ 与数据并行卡数 $N_{\mathrm{gpu}}$，单卡静态状态显存与单步通信量（按权重元素口径）满足：

$$
M_{\mathrm{state}}^{\mathrm{Z2}} = 2P + \frac{14P}{N_{\mathrm{gpu}}},\quad V_{\mathrm{comm}}^{\mathrm{Z2}} = 2P;\qquad
M_{\mathrm{state}}^{\mathrm{FSDP2/Z3}} = \frac{16P}{N_{\mathrm{gpu}}},\quad V_{\mathrm{comm}}^{\mathrm{FSDP2/Z3}} = 3P
\tag{H3-1}
$$

式中 $P$ 为模型总参数量，$N_{\mathrm{gpu}}$ 为数据并行 GPU 数，$M_{\mathrm{state}}$ 为单卡权重、梯度与优化器态总字节数，$V_{\mathrm{comm}}$ 为单步集合通信参数元素总量。

- **项 1 · `PyTorch FSDP2 (fully_shard / DTensor)`**：相比旧版 `FSDP1` 巨型 `FlatParameter` 拼接，`FSDP2` 以逐参数 `DTensor` 沿第 `0` 维分片，天然兼容“冻结音频/视觉编码器 + 仅训 Thinker 或 LoRA”的混合冻结图，无拼接碎片，且可直接与张量并行/序列并行组合 2D `DeviceMesh`。关键配置为按层 `fully_shard(layer, mesh=dp_mesh, mp_policy=MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32), reshard_after_forward=True)`；若显存充裕想省去反向权重 `AllGather`，可将 `reshard_after_forward=False` 按层退化为 ZeRO-2 通信模式。
- **项 2 · `DeepSpeed ZeRO-2 / ZeRO-3` 音频避坑**：`ZeRO-2` 在 `4×～8×A800` 训 `7B～14B` 全模态最稳健；切到 `ZeRO-3` 时除必须设 `ENABLE_AUDIO_OUTPUT=0`（见 §2.4）外，还须保证**同一步所有 rank 经过相同编码器分支**——若某 rank 当前微批恰好全是纯文本样本而其他 rank 含音频样本，须为纯文本 rank 注入 1 帧置零静音哑输入并乘以 `0.0` 损失掩码，避免 `audio_tower` 在反向 `AllGather` 发生跨卡永久死锁。

<a name="sec-6-2"></a>

### 6.2 项 3：`Ulysses` vs `Ring Attention` 序列并行与 $n_{\mathrm{kv}} \ge P_u$ 约束

当预训练或长会议微调扩窗至 `10–30 min`（`25 Hz` 对应 `15,000–45,000` 音频 token）时，单卡 `80 GiB` 仅激活显存即会触顶，必须启用序列并行将总长度 $L$ 切给 $P_{\mathrm{sp}} = P_u \cdot P_r$ 张卡：

$$
V_{\mathrm{Ulysses}} = \frac{4\, b_a\, B\, L\, d}{P_u}\!\left(1 - \frac{1}{P_u}\right)\ \ (P_u \le n_{\mathrm{kv}}), \qquad
V_{\mathrm{Ring}} = 2\, b_a\, B\, L\, d_{\mathrm{kv}}\!\left(1 - \frac{1}{P_r}\right)
\tag{H3-2}
$$

式中 $b_a$ 为激活字节宽（BF16 为 `2 B`），$B$ 为微批样本数，$L$ 为完整序列长度，$d$ 为模型隐藏维度，$d_{\mathrm{kv}} = n_{\mathrm{kv}} d_k$ 为键值投影总维度，$n_{\mathrm{kv}}$ 为 GQA 键值头数，$P_u$ 与 $P_r$ 分别为机内 `Ulysses` 与机间 `Ring` 并行度。

- **`Ulysses` 核心硬约束**（$n_{\mathrm{kv}} \ge P_u$）：`Ulysses` 通过 2 次 `All-to-All` 将 `(B, L/P_u, H, d_k)` 转置为 `(B, L, H/P_u, d_k)` 并直接调用原生 `FlashAttention varlen`。一旦 $P_u > n_{\mathrm{kv}}$（例如在 `n_kv = 4` 的 `Qwen2.5-Omni-7B` 上对 8 卡强开 `Ulysses=8`），会导致键值头无法整除或被迫重复广播 KV，因此机内 NVLink 严守 $P_u \le n_{\mathrm{kv}}$。
- **`Ring Attention` + Zig-Zag 折返与 `USP` 组合**：机间长序列走 `Ring`（环形异步点对点传 `K/V`，以在线 Softmax 掩盖通信），但必须采用 **Zig-Zag 折返配对**（卡 `0` 拿首尾块 `[0, 2P_r-1]`）消除因果下三角导致的末卡 `8×` 过载；**音频 3D TMRoPE 必须在切分前按全局真实时间下标计算完毕**，不要在各分片卡内从 `0` 重算。

<a name="sec-6-3"></a>

### 6.3 项 4～6：`Liger Kernel` 分块融合 CE、`DCP` 分布式检查点与 `cu_seqlens` Packing

大词表全模态模型（如 `Qwen2.5/3-Omni` 词表 $V = 152{,}064$）在标准 PyTorch 反向传播中会同时物化 `logits` 与 `d_logits` 两份 FP32 巨型张量。记打包长度 $N_{\mathrm{pack}}$ 与微块长度 $C_{\mathrm{blk}}$（如 `1,024`），标准交叉熵与 `Liger Kernel` 分块融合线性交叉熵（Fused Linear Cross-Entropy）的峰值显存之比为：

$$
M_{\mathrm{CE}}^{\mathrm{std}} = 8\, N_{\mathrm{pack}}\, V, \qquad
M_{\mathrm{CE}}^{\mathrm{Liger}} = 8\, C_{\mathrm{blk}}\, V, \qquad
\frac{M_{\mathrm{CE}}^{\mathrm{std}}}{M_{\mathrm{CE}}^{\mathrm{Liger}}} = \frac{N_{\mathrm{pack}}}{C_{\mathrm{blk}}}
\tag{H3-3}
$$

式中 $N_{\mathrm{pack}}$ 为打包后的单卡序列总 token 数，$V$ 为词表大小，$C_{\mathrm{blk}}$ 为 Triton 核内分块 token 大小，系数 `8` 对应前向 `logits` 与反向 `d_logits` 共两份 `4 B` FP32 缓冲。当 $N_{\mathrm{pack}} = 4{,}096, V = 152{,}064$ 时，标准实现单这一步就吃掉 **`4.64 GiB`**（`8,192` 长窗达 `9.28 GiB`），而开 `Liger Kernel` 切块 `C_blk = 512` 后显存直降 `8×` 至 **`0.58 GiB`**（`< 1.0 GiB`）。

| 黑盒模块 | 核心开关与 API 入口 | 实操验收红线与高频避坑 |
| :--- | :--- | :--- |
| **项 4 · `Liger Kernel` 分块融合 CE** | `ms-swift`: `--use_liger_kernel true`；自定义脚本调用 `LigerFusedLinearCrossEntropyLoss(ignore_index=-100)` | 务必显式传递 `ignore_index=-100` 忽略 `<|audio_pad|>` 与系统提示段；验证与标准 FP32 CE 的前向损失偏差 `< 1e-4` |
| **项 5 · `DCP` 分布式检查点续训** | `torch.distributed.checkpoint as dcp`（`dcp.save` / `dcp.load` + `get_state_dict` + `AsyncStager`） | 原生支持 `8 卡 → 4 卡` 跨拓扑自动 Reshard；除模型与 FP32 AdamW 态外，必须同步落盘 `global_step`、RNG 种子与 `Lhotse` 分片游标，重启后首步损失偏差须 `< 5%` |
| **项 6 · `cu_seqlens` Packing** | `flash_attn_varlen_func(..., cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, causal=True)` | 每条样本边界处强制复位 `position_ids = 0` 与 3D TMRoPE `t_cur = 0`，且全部 `<|audio_pad|>` 置 `labels = -100`；实测可把补零浪费从 `51.45%–65%` 压至 `0.0%`（零跨样本串话） |

```python
# 6 项多卡黑盒最小组合骨架：FSDP2 + Liger Fused CE + DCP 异步保存（PyTorch >= 2.5，隔离环境）
import torch
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard


def wrap_fsdp2_and_save_dcp(model, optimizer, dp_mesh, ckpt_dir: str, step: int) -> None:
    mp_policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    for layer in model.thinker.layers:
        fully_shard(layer, mesh=dp_mesh, mp_policy=mp_policy, reshard_after_forward=True)
    fully_shard(model.thinker, mesh=dp_mesh, mp_policy=mp_policy, reshard_after_forward=True)

    # 统一收集分布式 DTensor 状态，支持任意不同卡数拓扑无缝 Reshard 续训
    model_sd, optim_sd = get_state_dict(model.thinker, optimizer)
    dcp.save({"model": model_sd, "optimizer": optim_sd, "step": step}, checkpoint_id=ckpt_dir)


def resume_dcp_checkpoint(model, optimizer, ckpt_dir: str) -> int:
    model_sd, optim_sd = get_state_dict(model.thinker, optimizer)
    state = {"model": model_sd, "optimizer": optim_sd, "step": 0}
    dcp.load(state, checkpoint_id=ckpt_dir)
    set_state_dict(model.thinker, optimizer, model_state_dict=state["model"], optim_state_dict=state["optimizer"])
    return int(state["step"])
```

---

<a name="sec-7"></a>

## 7. 音频 RL 42 篇全景承接：26 篇扩展战域总表（`[B-官方文档与论文]`）

正文 [第 26 章 `§26.1`](../../../../chapters/28_audio-online-rl-grounding-mgrd-selfsup.md#sec-28-1) 已围绕 Thinker 四大战场与 Talker 边界精剖了 **16 篇**里程碑主讲文献。为保持主文因果推演流畅且不遗漏任何一线工程路线，下表按相同的五大分组完整承接其余 **26 篇扩展战域文献**（`16 + 26 = 42` 篇闭环；所有 arXiv 编号均通过 `schema/arxiv_verified_allowlist.json` 一手白名单校验）：

| 编号与工作 | 验证 arXiv ID | 战域分组 | 核心机制与奖励 / 干预信号 | 工程落地要点与适用边界 |
| :--- | :---: | :--- | :--- | :--- |
| **01. Contextual Biasing RL-ASR** | `2512.21828` | 战场一 · ASR/抗幻觉 | 热词检索结合 RL 奖励动态校准偏置强度 | 解决垂直人名/地名漏识，需防热词空命中误触发 |
| **02. Search-ASR** | `2612.38649` | 战场一 · ASR/抗幻觉 | 训练语音 Agent 主动检索外部实体库修正转写 | 适合专有名词密集场景，受外部检索延迟预算约束 |
| **03. Rebellion** | `2511.09682` | 战场一 · ASR/抗幻觉 | 强噪声扰动条件下的鲁棒音频推理 RL 训练 | 显著缓解真实嘈杂信道中推理链坍塌与猜测 |
| **04. TAG-Bench** | `2609.01542` | 战场一 · ASR/抗幻觉 | 时序声学接地多任务定位基准与边界评估 | 配合 `TEMPO` `tIoU` 奖励验收毫秒级起止误差 |
| **05. Whisper-SAE Steering** | `2606.07473` | 战场一 · ASR/抗幻觉 | 隐藏表示转向 + 稀疏自编码器抑制非语音幻觉 | 无需全量重训，直接与仓内 `r07` 挂钩配方联动 |
| **06. Hallucination Space Proj** | `2609.04561` | 战场一 · ASR/抗幻觉 | 识别并投影剔除 Whisper 解码期幻觉特征子空间 | 推理期轻量投影，降低静音段高频语料脑补 |
| **07. Attention-to-Semantics Hallu** | `2611.25789` | 战场一 · ASR/抗幻觉 | 跨注意力到语义层联合检测与缓解声事件幻觉 | 专治未出现声源的“看提示脑补事件”故障 |
| **08. Steering Where to Listen** | `2606.11400` | 战场一 · ASR/抗幻觉 | 指令式激活转向重定音频大模型时间注意力落点 | 缓解长音频中注意力漂移至句首/句尾的偏置 |
| **09. Audio-CoT** | `2501.07246` | 战场二 · 长链推理 | 系统实证音频思维链早期增益与过长退化拐点 | 提示长 CoT 须绑定声学锚定，不宜盲目拉长 |
| **10. Audio-Reasoner (CoTA)** | `2503.02318` | 战场二 · 长链推理 | 四步结构化声学推理数据与长链冷启动范式 | 适合为纯 RL 阶段提供高质量 `<think>` 暖启底座 |
| **11. EchoInk-R1** | `2505.04623` | 战场二 · 长链推理 | 面向音视频联合理解的跨模态同步推理 RL | 防止视频场景退化为单看画面忽略声音线索 |
| **12. Step-Audio-R1.5** | `2604.25719` | 战场二 · 长链推理 | 揭露“可验证奖励陷阱”，转向 Rubric 生成式 RM | 平衡高分推理与口语共情，避免压成冷漠答题机 |
| **13. NemotronLabs VoiceChat** | `2609.21967` | 战场三 · 工具/双工 | 开源 11B 端到端全双工语音对话与工具调用模型 | 商用部署前须单独核查 OpenMDW v1.1 权重许可 |
| **14. DuplexSLA** | `2605.20755` | 战场三 · 工具/双工 | 160 ms 共享时钟同步用户音、助手音与动作通道 | 工具调用快于级联 `4.3×`，需限速动作 token 数 |
| **15. Hear, Localize & Reason** | `2610.21588` | 战场三 · 工具/双工 | 音视频空间场景定位与跨模态几何推理框架 | 与 `SONATINE` 工具链互补，面向具身与多声道理解 |
| **16. Anchor-Producer** | `2612.12517` | 战场三 · 工具/双工 | “早发声、晚承诺”边说边想全双工推理架构 | 压低首音等待，同时为深思考预留异步修正窗口 |
| **17. WavReward** | `2505.09558` | 战场四 · 多轴裁判 | 面向口语对话系统的通用多维音频奖励评估器 | 从原始语音评价韵律与语义，替代纯文本裁判 |
| **18. Dual-Axis GRM** | `2604.14920` | 战场四 · 多轴裁判 | 解耦“语义正确性”与“轮次鲁棒性”双轴生成式 RM | 解决交互对齐中内容质量与打断时机互相拉扯 |
| **19. DeepSeekMath (GRPO)** | `2402.03300` | 底座 · 优化器/偏好 | 去除 Critic 网络，以组内相对优势替代价值估计 | 音频在线 RLVR 标准基座，大幅节省单卡显存 |
| **20. DAPO** | `2503.14476` | 底座 · 优化器/偏好 | 动态重采样去零方差组 + Clip-Higher + token-mean | 根治音频 GRPO 全对/全错梯度归零与长度偏置 |
| **21. Dr. GRPO** | `2503.20783` | 底座 · 优化器/偏好 | 移除长度归一化与组标准差除数偏置 | 适合短声学感知题与长推理题同批混训 |
| **22. GSPO** | `2507.18071` | 底座 · 优化器/偏好 | 序列级几何平均重要性比率 + 极窄裁剪（`3e-4/4e-4`） | 30B+ 稀疏 MoE 音频长链 RL 稳定收敛主力 |
| **23. SAPO** | `2511.20347` | 底座 · 优化器/偏好 | 温度可控软门控取代硬截断平滑抑制离群比率 | 降低 MoE 专家路由抖动带来的梯度方差尖峰 |
| **24. CISPO** | `2506.13585` | 底座 · 优化器/偏好 | 直接裁剪重要性权重本身，保留罕见反思 token 梯度 | 保护复杂多步推理与工具纠错中的关键转折词 |
| **25. MPO** | `2509.00685` | 底座 · 优化器/偏好 | 面向 LM-TTS 的多维偏好优化（WER/音色/自然度） | 抑制单一字错率偏好诱发的韵律平化与语速拖沓 |
| **26. VoiceJudge** | `2612.18832` | 底座 · 优化器/偏好 | 人类对齐的多维语音评估与后训练奖励裁判模型 | 兼作发版前自动回归护栏与离线/在线偏好打分器 |

---

<a name="sec-8"></a>

## 8. 单卡 `1×A800-80GB` 实存配方脚本入口（`r01 / r02 / r03 / r07`）（`[A-一手源码核验]` / `[C-隔离环境复现配方]`）

为避免教程脚本停留在纸面，仓库 `codes/recipes/` 直接内置了 8 套经 fail-closed 硬件策略校验的实存可执行配方脚本（其中 `r01 / r02 / r03 / r07` 归口本手册训练、RLVR 与安全防御链路，`r04 / r05 / r06 / r08` 与 `live_mic_100loc.py` 归口 [手册 04](04_serving_edge_and_voice_agents.md#sec-8)）。所有脚本均默认支持纯 CPU `--mode dry-run`（仅依赖 Python 标准库与 NumPy 秒级核验张量形状、掩码与显存账本），并在 GPU 模式严格执行硬件微架构分流：

- **`1×A800-80GB (sm_80, CUDA 12.4)`**：仅允许 **`BF16` / `FP32` / `TF32` / `W4A16` 或 `W8A16 Marlin`**，fail-closed 拒绝 `fp8_native`、`nvfp4` 与 `cu130` 轮子（退出码 `2`）；
- **`RTX 4090 (sm_89)`**：允许原生 `FP8` 与 `BF16`；**`RTX Pro 5000 (sm_120)`**：允许 `NVFP4`、`FP8` 与 `BF16`。

![Vol.8 单卡 A800 实存配方脚本矩阵与五大实战营拓扑](../../../../figures/svg/svg_v3_v8_01_a800_recipes_5workshops.svg)

*上图串联了 Vol.8 全部 `1×A800-80GB` 实存配方脚本（`r01–r08` + `eval_bench` + `live_mic_100loc`）与五大零 GPU 实战营的上下游衔接路径；训练与安全防御侧四套核心脚本的参数、实测 dry-run 指标与归口章节如下：*

| 实存脚本路径 | 对应章节 | 核心验证机制与默认参数 | `1×A800 (sm_80, BF16)` 实测 `dry-run` 读数 |
| :--- | :--- | :--- | :--- |
| [`codes/recipes/r01_whisper_lora_sft_a800.py`](../../../../codes/recipes/r01_whisper_lora_sft_a800.py) | `Ch07 / Ch24` | `whisper-large-v3-turbo`（`d=1280, 32L/4L`），`lora_rank=16, alpha=32`，`micro=16, accum=4 (global=64)`，`labels=-100` 屏蔽前 4 个提示 token | 实载真实 specimen 配置；`step0` LoRA 增量精确 `0.0`，`labels=-100` 屏蔽 `8` 提示位 / 监督 `24` token，单卡 `80 GiB` 安全裕度充足 |
| [`codes/recipes/r02_qwen_omni_thinker_sft_a800.py`](../../../../codes/recipes/r02_qwen_omni_thinker_sft_a800.py) | `Ch13 / Ch23 / Ch24` | `Qwen2.5-Omni-7B / Qwen3-Omni-30B-A3B` Thinker，`pack_max_tokens=4096`，`lora_rank=32`，解冻音频投影器 + `cu_seqlens` 块对角打包 | `cu_seqlens=[0,102,322,804,936]`，`<\|audio_pad\|>` (`151646`) 100% 置 `-100`，零跨样本泄露；补零浪费从 `51.45%` 降至 `0.0%`；单卡总显存 **`28.98 GiB`**（落在 `[27.1, 33.7] GiB` 目标包络） |
| [`codes/recipes/r03_qwen_omni_grpo_mgrd_a800.py`](../../../../codes/recipes/r03_qwen_omni_grpo_mgrd_a800.py) | `Ch25 / Ch26` | `group_size=8`，DAPO 零方差组过滤 + GSPO 紧裁剪（`3e-4 / 4e-4`）+ `k3` KL（`beta=0.01`）+ MGRD 遮音门控（`theta_g=0.65`） | 精准丢弃全 1/全 0 组，拦截 `r_masked=0.95` 文本捷径；单卡 LoRA 切换参考适配器约 **`46.5 GiB`**，并支持 `--num-gpus 8 --num-nodes 2` 多机 FSDP/ZeRO-3 DDP |
| [`codes/recipes/r07_sarsteer_audiosae_guard_a800.py`](../../../../codes/recipes/r07_sarsteer_audiosae_guard_a800.py) | `Ch16 / Ch27` | Top-K AudioSAE（`d=1280, 8×` 字典 `10,240, top_k=32`）残差保护减法（`gamma=1.20`，硬拦截 `> 1.8`）+ SARSteer `rank=16` SVD 正交安全投影 | 幻觉投影直降 **`80.0%`** 且干净语音残差 MSE 为 `0.0`；良性语音安全子空间最大漂移 **`< 1e-10`**；推理挂钩增量仅 **`+0.049 GiB`**（SAE 训练总显存 `2.24 GiB`） |

在仓库根目录直接运行以下四条零 GPU 核验命令，即可秒级复现上表全部 JSON 指标（启动真实 GPU 训练时仅需将 `--mode dry-run` 切换为 `--mode train` 并激活 §1.2 对应 CUDA 12.4 隔离环境）：

```bash
# 1. 四套单卡 A800 训练/RLVR/安全防御配方离线预检（纯 CPU，仅依赖 stdlib + NumPy）
.venv/bin/python codes/recipes/r01_whisper_lora_sft_a800.py --mode dry-run --arch sm_80 --dtype bf16 --cuda-tag cu124
.venv/bin/python codes/recipes/r02_qwen_omni_thinker_sft_a800.py --mode dry-run --variant qwen2_5_omni_7b --arch sm_80 --dtype bf16
.venv/bin/python codes/recipes/r03_qwen_omni_grpo_mgrd_a800.py --mode dry-run --arch sm_80 --dtype bf16 --group-size 8 --mgrd-theta-g 0.65
.venv/bin/python codes/recipes/r07_sarsteer_audiosae_guard_a800.py --mode dry-run --arch sm_80 --dtype bf16 --gamma 1.20

# 2. 验证 fail-closed 硬件红线（在 sm_80 上误传原生 fp8 或 cu130 时必须以退出码 2 拦截）
.venv/bin/python codes/recipes/r02_qwen_omni_thinker_sft_a800.py --mode dry-run --arch sm_80 --dtype fp8_native || echo "Blocked as expected"
```

---

## 延伸与关联导航

- 语音缩放律、双轨清洗、`JIT-17` 防污染、`G33` 打包与多卡预训练：详见正文 [第 23 章 · 音频数据工程与全模态预训练](../../../../chapters/20_data-pipelines-scaling-omni-pretraining.md)。
- 抗遗忘 MoLoRA、单卡 `1×A800` 显存对账与离线偏好优化：详见正文 [第 24 章 · 多模态指令微调与离线偏好](../../../../chapters/21_multimodal-sft-antiforget-offline-pref.md)。
- 在线强化学习优化器、Thinker 四大战场、MGRD 遮音反事实听诊与完整推导：详见正文 [第 25 章 · 音频在线强化学习（上）](../../../../chapters/27_audio-online-rl-optimizers-engines.md)、[第 26 章 · 音频在线强化学习（下）](../../../../chapters/28_audio-online-rl-grounding-mgrd-selfsup.md) 与 [附录 C §C.1](../../../../chapters/66_appendix-proofs-derivation.md#sec-c-1)（配套图 [`fig123`](../../../../figures/fig123_concept_audio_rl_taxonomy.png)、[`fig124`](../../../../figures/fig124_concept_duplexpo_mgrd_windows.png)、[`fig157`](../../../../figures/fig157_ch10_dpo_duration_bias_simpo_kto.png)、[`fig158`](../../../../figures/fig158_ch10_rl_gate_dapo_sapo_cispo.png) 与 [`fig166`](../../../../figures/fig166_concept_multistream_sft_mask_antiforget.png)）。
- 音频安全纵深护栏、AudioSAE 激活转向与伪造定位水印：详见正文 [第 27 章 · 音频安全护栏](../../../../chapters/32_audio-llm-safety-attacks-guardrails.md) 与 [第 28 章 · 伪造定位与神经水印](../../../../chapters/33_deepfake-tfl-anonymization-watermarks.md)。
- 端到端双语 Omni LoRA 微调与评测部署综合实战：详见 [手册 07 · 营 3](07_capstone_voice_agent_and_omni_sft.md#ws-03)。
- 零 GPU 复现 GRPO、GSPO 与 DiffRO 梯度：详见 [手册 05](05_exercises_audio_and_labs.md#sec-2-3) 与 Lab 5。
- 上游训练框架与许可台账：详见 [`SOURCES.lock.json`](../SOURCES.lock.json) 与 [手册 06](06_benchmarks_errata_and_licenses.md#sec-3-3)。
