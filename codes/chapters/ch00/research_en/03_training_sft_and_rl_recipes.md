# Handbook 03: Pre-Training, Multimodal SFT & Audio RL Recipes (HB-03)

🌐 [简体中文](../research/03_training_sft_and_rl_recipes.md) ｜ **English**

> **Handbook Scope**: Companion to Chapter 11 and Appendix C `§21.1`, covering isolated multi-GPU training environments, local `ms-swift-fork` source auditing, DeepSpeed ZeRO-3 audio-output deadlock mechanics, `verl-omni` distributed reinforcement learning, `Lhotse`/`Emilia-Pipe` data engineering, and a comparative selection matrix of open-source audio training frameworks.
> **Evidence Badges**: Tagged per [`README.md`](README.md) with **`[A-Source Verified]`**, **`[B-Official Docs & Paper]`**, and **`[C-Isolated GPU Recipe]`**; all upstream repository URLs and four-layer licenses align with [`SOURCES.lock.json`](../SOURCES.lock.json).

---

## 1. Isolated GPU Training Environments & Memory Baselines (`[C-Isolated GPU Recipe]`)

The root `.venv` locks only six zero-GPU dependencies so all 331 pure-NumPy exercises and offline PDF builds stay deterministic across platforms. Create dedicated virtual environments outside the repository for PyTorch, DeepSpeed, Megatron-Core, or `verl-omni` multi-GPU jobs so the base `.venv` stays clean.

```bash
# Environment A: ms-swift audio/omni SFT and GRPO/GSPO (PyTorch + DeepSpeed + vLLM)
python3 -m venv ~/venvs/omni-train-swift
source ~/venvs/omni-train-swift/bin/activate
pip install --upgrade pip
pip install "torch>=2.5" "torchaudio>=2.5" "transformers>=4.50" "deepspeed>=0.15"
pip install "qwen-omni-utils>=0.0.9" "soundfile" "decord" "trl" "math_verify"
pip install "git+https://github.com/modelscope/ms-swift.git"

# Environment B: verl + verl-omni distributed multi-GPU RL (FSDP/Megatron + vllm-omni rollout)
python3 -m venv ~/venvs/omni-rl-verl
source ~/venvs/omni-rl-verl/bin/activate
pip install --upgrade pip
pip install "ray[default]" "vllm" "vllm-omni" "verl" "soundfile" "librosa"
# Install verl-omni plugin and set VERL_USE_EXTERNAL_MODULES=verl_omni
git clone https://github.com/verl-project/verl-omni.git ~/src/verl-omni
pip install -e ~/src/verl-omni --no-deps
```

Omni-modal training memory is governed jointly by backbone weights, optimizer states, variable-length audio activations, and optional Talker or rollout engines. The table below summarizes measured GPU counts and per-GPU VRAM baselines across all recipes in this handbook:

| Training Job & Model | Framework & Parallelism | Precision & Key Flags | Measured GPUs x VRAM | Primary Memory Bottleneck |
| :--- | :--- | :--- | :---: | :--- |
| **Qwen2-Audio-7B Single-GPU LoRA** | `ms-swift` single-GPU `swift sft` | BF16, frozen audio tower & aligner, `r=8` | 1x24–48 GiB | Variable-length Mel activations and `max_length=2048` |
| **Qwen2.5-Omni-7B 4-Modal SFT** | `ms-swift` + DeepSpeed ZeRO-2 | BF16, LoRA `all-linear`, `ENABLE_AUDIO_OUTPUT=1` | 4x35 GiB | Mixed AV batch activations and resident Talker |
| **Qwen3-Omni-30B-A3B Transformers SFT** | `ms-swift` + FlashAttention packing | BF16, LoRA, `--packing true` | 2x48 GiB | Full 30.5B MoE resident weights and expert activations |
| **Qwen3-Omni-30B-A3B ZeRO-3 SFT** | `ms-swift` + DeepSpeed ZeRO-3 | BF16, `--experts_impl grouped_mm --padding_free true` | 2x60 GiB | ZeRO-3 cross-rank parameter gather and batch size 8 |
| **Qwen3-Omni-30B-A3B Megatron MoE** | `ms-swift` `megatron sft` (`EP=2`) | BF16, `ENABLE_AUDIO_OUTPUT=0`, SP + full recompute | 2x50 GiB | Expert-parallel All-to-All traffic and packed sequence length |
| **Qwen2.5-Omni-7B Multimodal GRPO** | `ms-swift` `swift rlhf` + ZeRO-2 | BF16, LoRA, `G=8`, `max_length=8192` | 4x50 GiB | 8-way long completion activations and policy ratio buffers |
| **GSPO Sequence-Level Full RLVR** | `ms-swift` / `verl-omni` + vLLM | BF16, colocated vLLM, `sleep_level=1`, `G=16` | 8x80 GiB | 16-way 8k CoT rollouts and KV-cache footprint |

---

## 2. `ms-swift-fork` Source Audit & Training Recipes (`[A-Source Verified]`)

Every file path, class name, environment variable, and CLI flag in this section is verified line by line against the local `ms-swift-fork` repository. The framework registers audio and omni models across `swift/model/models/` and `swift/template/templates/`, letting uniform `swift sft`, `megatron sft`, and `swift rlhf` commands drive multiple model generations.

### 2.1 Registry of 11 Audio & Omni Model Families (`[A-Source Verified]`)

Auditing `swift/model/models/` and its companion templates confirms native support for 11 audio and omni model families spanning pure audio understanding, streaming ASR, Thinker–Talker omni models, and on-device full-duplex architectures:

| No. | Model Type Key | Source File | Loader / Template Class | Supported Modalities & Checkpoints | Key Dependencies & Training Notes |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 1 | `qwen_audio` | `swift/model/models/qwen.py` | `QwenAudioLoader` | Audio + text (Qwen-Audio) | Legacy Whisper encoder interface with fixed 30 s window |
| 2 | `qwen2_audio` | `swift/model/models/qwen.py` | `Qwen2AudioLoader` | Audio + text (Qwen2-Audio-7B) | Example scripts require `transformers==4.48.*` |
| 3 | `qwen2_5_omni` | `swift/model/models/qwen.py` | `Qwen2_5OmniLoader` / `Qwen2_5OmniTemplate` | Text + image + audio + video (3B / 7B) | Requires `qwen_omni_utils` and `decord`; 3B weights are non-commercial |
| 4 | `qwen3_omni_moe` | `swift/model/models/qwen.py` | `Qwen3OmniLoader` / `Qwen3OmniTemplate` | 4-modal MoE (30B-A3B Instruct/Thinking/Captioner) | Requires `qwen_omni_utils>=0.0.9`; attaches mixed-batch patch automatically |
| 5 | `qwen3_asr` | `swift/model/models/qwen.py` | `Qwen3ASR` loader & template | Multilingual ASR & timestamps (0.6B / 1.7B) | 12.5 Hz AuT encoder; full Apache-2.0 open release |
| 6 | `minicpmo` | `swift/model/models/minicpm.py` | MiniCPM-o series loader & template | On-device AV full-duplex (MiniCPM-o 2.6 / 4.5) | Distinguish half-duplex dialogue templates from 1 Hz unit-sliced templates |
| 7 | `step_audio` | `swift/model/models/stepfun.py` | Step-Audio loader & template | Dual-codebook speech understanding & chat (Step-Audio-Chat) | 16.7 Hz semantic and 25 Hz acoustic 2:3 interleaved stream |
| 8 | `step_audio2_mini` | `swift/model/models/stepfun.py` | Step-Audio 2 mini loader | 8B native speech dialogue and tool calling | Apache-2.0; strong lightweight baseline for native S2S fine-tuning |
| 9 | `llama3_1_omni` | `swift/model/models/llama.py` | LLaMA-Omni loader & template | Whisper + Llama-3.1-8B speech dialogue | Upstream weights subject to academic NC and Llama community terms |
| 10 | `megrez_omni` | `swift/model/models/mllm.py` / `megrez.py` | Megrez-Omni loader & template | Lightweight edge image-text-audio model | Well suited to single-GPU edge compression and multimodal SFT |
| 11 | `xcomposer2_5_ol_audio` | `swift/model/models/internlm.py` | InternLM-XComposer2.5-OL audio branch | Real-time image-text-audio backbone | Relies on a dedicated alignment projector for the audio branch |

### 2.2 Single-GPU Audio LM LoRA Fine-Tuning Recipe (`[A-Source Verified]`)

For audio understanding or domain ASR adaptation, `examples/train/multimodal/audio.sh` gives the cleanest production baseline. Freezing the vision/audio encoder tower and cross-modal aligner while attaching `rank=8, alpha=32` LoRA adapters to backbone linear layers fine-tunes `Qwen2-Audio-7B-Instruct` on a single 24–48 GiB GPU:

```bash
# Source path: ms-swift-fork/examples/train/multimodal/audio.sh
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

Custom audio SFT datasets follow JSONL format with `<audio>` placeholders inside message strings and ordered absolute file paths in the sibling `audios` array. To preserve general text reasoning during fine-tuning, set `freeze_aligner` to `false` while mixing 30%–50% text-only instruction replay samples:

```json
{"messages": [{"role": "user", "content": "<audio>Transcribe this utterance and classify the speaker's emotion."}, {"role": "assistant", "content": "Transcript: The flight has been delayed by two more hours.\nEmotion: angry"}], "audios": ["/data/wavs/clip_001.wav"]}
```

### 2.3 Four-Modal Omni DeepSpeed ZeRO-2 Joint SFT Recipe (`[A-Source Verified]`)

When a single batch mixes text, image, audio, and video samples, video frame counts and resolution caps dominate peak activation memory. The verified 4x35 GiB script `examples/train/multimodal/omni/sft.sh` caps `VIDEO_MAX_PIXELS`, `FPS_MAX_FRAMES`, and `MAX_PIXELS` via environment variables and trains all four modalities under `--deepspeed zero2`:

```bash
# Source path: ms-swift-fork/examples/train/multimodal/omni/sft.sh (4 * 35 GiB)
nproc_per_node=4

# Warning: if switching to DeepSpeed ZeRO-3, you MUST set ENABLE_AUDIO_OUTPUT=0 (see §2.4)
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

Two companion scripts in the same repository are directly reusable: `examples/train/packing/qwen2_5_omni.sh` enables sequence packing to curb padding waste on short multimodal clips, and `examples/export/quantize/omni/gptq.sh` applies GPTQ quantization to the Thinker backbone post-SFT without degrading the acoustic front-end or vocoder.

### 2.4 Line-by-Line Mechanics of the DeepSpeed ZeRO-3 `ENABLE_AUDIO_OUTPUT=0` Trap (`[A-Source Verified]`)

Both `examples/train/multimodal/omni/sft.sh` (line 5) and `docs/source/Instruction/Command-line-parameters.md` (line 890) warn that **training Qwen2.5-Omni or Qwen3-Omni under DeepSpeed ZeRO-3 requires `ENABLE_AUDIO_OUTPUT=0` (or `False`)**. Omitting this flag causes deadlocks, gradient-sync timeouts, or `AssertionError` crashes on multi-GPU runs.

Tracing `swift/model/models/qwen.py` and `swift/model/utils.py` exposes the exact failure chain:

1. **Talker instantiated at config load (`qwen.py` L1654–L1660 and L1861–L1867)**: Both `Qwen2_5OmniLoader.get_config()` and `Qwen3OmniLoader.get_config()` read `get_env_args('ENABLE_AUDIO_OUTPUT', bool, None)`. If unset, the checkpoint's default `enable_audio_output = True` persists, causing `from_pretrained()` to instantiate `model.thinker`, `model.talker`, and `model.token2wav` inside the module tree.
2. **Forward pass hijacked to Thinker (`qwen.py` L1667, L1876 and `use_submodel_func`)**: Immediately after loading, both loaders invoke `use_submodel_func(base_model, 'thinker')` from `swift/model/utils.py`, redirecting top-level `forward`, `generate`, `get_input_embeddings`, and `gradient_checkpointing_enable` straight to `base_model.thinker`. Consequently, SFT steps traverse only `thinker` and its towers, leaving `talker` and `token2wav` completely untouched.
3. **Silent tolerance under ZeRO-2 vs. sharding hook deadlock under ZeRO-3**: Under **DeepSpeed ZeRO-2**, parameters are not sharded across ranks, so unused `talker` weights merely waste static VRAM without blocking gradient reduction. Under **DeepSpeed ZeRO-3**, initialization installs parameter-sharding and forward/backward `all-gather` lifecycle hooks on every registered submodule. Because `talker` is sharded yet permanently bypassed by `use_submodel_func`, parameter gather counts, mixed-precision checkpoint saves, and cross-rank barriers desynchronize and deadlock while wasting sharded VRAM.

```python
# Verified snippet: ms-swift-fork/swift/model/models/qwen.py (L1861-L1881, Qwen3OmniLoader)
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
    use_submodel_func(base_model, 'thinker')  # Top-level forward routes exclusively to thinker
    patch_get_input_embeddings(base_model.thinker.visual, 'patch_embed')
    patch_get_input_embeddings(base_model.thinker.audio_tower, 'conv_out')
    return model
```

**Workarounds & Weight Re-Assembly**:

- **Training Thinker with ZeRO-3 or Megatron-Core**: Always prepend `ENABLE_AUDIO_OUTPUT=0` so `from_pretrained()` skips loading `talker` and `token2wav` entirely. At inference time, restore speech generation by attaching the trained LoRA adapter to the full base checkpoint containing Talker, or overwrite the Thinker shard inside the full directory with merged weights.
- **When end-to-end Talker fine-tuning is genuinely required**: Never enable ZeRO-3 along the `use_submodel_func(base_model, 'thinker')` path. Use a decoupled two-stage curriculum—train Thinker first, freeze it, then align Talker speech tokens with a dedicated script (see `Gander`'s Stage 1 / Stage 2 split in Handbook 04).

### 2.5 Three Parallelism Recipes for Qwen3-Omni-30B-A3B MoE (`[A-Source Verified]`)

For sparse MoE omni models like `Qwen3-Omni-30B-A3B-Instruct` (30.5B total / 3.3B active parameters), `ms-swift-fork` offers a three-tier escalation ladder from Transformers to Megatron-Core, plus Ascend NPU scripts under `examples/ascend/train/qwen3_omni/`:

- **Tier 1 (Transformers + Packing, 2x48 GiB)**: `examples/models/qwen3_omni/transformers.sh` sets `--packing true --attn_impl flash_attn --gradient_checkpointing true` for rapid small-scale instruction checks.
- **Tier 2 (Transformers + ZeRO-3 + Grouped MM, 2x60 GiB)**: `examples/models/qwen3_omni/zero3.sh` adds `--experts_impl grouped_mm --padding_free true --deepspeed zero3`, fusing sparse expert GEMMs into one grouped kernel (always pass `ENABLE_AUDIO_OUTPUT=0` in production launches).
- **Tier 3 (Megatron-Core Expert Parallelism `EP=2`, 2x50 GiB)**: `examples/megatron/multimodal/omni/moe.sh` delivers the highest long-sequence throughput:

```bash
# Source path: ms-swift-fork/examples/megatron/multimodal/omni/moe.sh (2 * 50 GiB)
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

Four switches are critical for MoE omni stability and speed: `--moe_permute_fusion true` and `--moe_grouped_gemm true` fuse token routing with grouped expert GEMMs; `--moe_shared_expert_overlap true` hides cross-GPU communication behind shared-expert compute; `--moe_aux_loss_coeff 1e-3` stops audio tokens from collapsing onto a handful of experts; and `--cross_entropy_loss_fusion true` eliminates large-vocabulary logit memory spikes.

### 2.6 Omni GRPO & GSPO Post-Training Source & Recipes (`[A-Source Verified]`)

Auditing `swift/rl_core/grpo_algorithm.py`, `swift/rlhf_trainers/grpo_trainer.py`, `swift/megatron/trainers/grpo_trainer.py`, and `swift/ray/megatron/grpo_trainer.py` confirms online RL support from single-node Hugging Face up to colocated or disaggregated Megatron + Ray clusters, spanning **GRPO**, **GSPO**, **RLOO**, **REINFORCE++**, **SAPO**, **CHORD**, **FIPO**, and **TreePO**.

Inside `swift/rl_core/grpo_algorithm.py`, `compute_rewards_per_func()` accepts the online batch of `GRPOSample` objects, automatically dispatches synchronous rule verifiers, async coroutines (via `asyncio.run`), or `nn.Module` reward models, and assembles the `[N, n_funcs]` reward matrix used for group-relative advantage normalization.

#### Recipe A: Qwen2.5-Omni-7B Multimodal GRPO (4x50 GiB, ZeRO-2)

```bash
# Source path: ms-swift-fork/examples/train/grpo/qwen2_5_omni/grpo.sh (4 * 50 GiB)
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

#### Recipe B: GSPO Sequence-Level Importance Sampling Switches (`[A-Source Verified]`)

On MoE omni backbones such as Qwen3-Omni, token-level importance ratios suffer severe variance collapse under expert-routing jitter and long CoT traces. Verified in `examples/train/grpo/internal/gspo.sh`, GSPO (`arXiv:2507.18071`) activates via five focused flags in `ms-swift`:

- `--importance_sampling_level sequence`: Switches ratios from token level to length-normalized sequence geometric means $\bar{\rho}_j(\theta)$;
- `--epsilon 3e-4 --epsilon_high 4e-4`: Applies tight asymmetric sequence-level clipping bounds (orders of magnitude narrower than standard `0.2` in PPO/GRPO);
- `--beta 0.0`: Disables static reference KL penalties on verifiable rule-reward tasks so the policy can discover sharper acoustic reasoning paths;
- `--steps_per_generation 32`: Splits each rollout batch into 4 mini-batch updates matching paper §5.1 (counted in micro-batches under HF GRPO, i.e., `4 * gradient_accumulation_steps`);
- `--use_vllm true --vllm_mode colocate --offload_optimizer true --offload_model true --sleep_level 1`: Sleeps colocated vLLM engines between rollout and update phases to reclaim VRAM for long CoT sampling.

---

## 3. Distributed Multimodal RL: `verl` & `verl-omni` (`[B-Official Docs & Paper]` / `[C-Isolated GPU Recipe]`)

At 30B+ MoE scale or multi-node AV rollout lengths, generation routinely consumes over 70% of wall-clock time. ByteDance's `verl-project/verl` (formerly `volcengine/verl`, Apache-2.0) and its official omni extension `verl-project/verl-omni` (Apache-2.0) decouple FSDP/Megatron training workers from asynchronous `vllm-omni` rollout engines through HybridFlow.

### 3.1 Driving Qwen3-Omni Thinker GRPO/GSPO with `verl-omni` (`[C-Isolated GPU Recipe]`)

Always export `VERL_USE_EXTERNAL_MODULES=verl_omni` before launch so the multimodal data collator and `vllm_omni` rollout backend register properly. The repo ships preset `examples/gspo_trainer/qwen3_omni/run_qwen3_omni_thinker_gspo_lora_avqa_v1.sh`; a minimal general invocation looks like this:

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

### 3.2 Verifiable Audio Reward Plugin (RLVR) Design Templates (`[B-Official Docs & Paper]`)

As Chapter 11 explains, coarse rule rewards paired with unbounded text CoTs drive audio reasoning models into inverted scaling via text-proxy hallucination (`Step-Audio-R1`, `arXiv:2511.15848`). In `ms-swift` `--external_plugins` or custom `verl-omni` `reward_manager` hooks, combine task-specific verifiable signals as follows:

| Task Family | Primary Verifiable Accuracy Reward $R_{\mathrm{acc}}$ | Auxiliary Format & Anti-Collapse Penalty | Anti-Hacking Safeguards |
| :--- | :--- | :--- | :--- |
| **ASR / Code-Switched Transcription** | $\max(0, 1 - \mathrm{WER}(y, y^*))$ or $\mathbb{I}[\mathrm{WER} < \tau]$ | Script-consistency penalty (blocks unwanted romanization) | Freeze one text normalizer so punctuation noise never injects fake gradients |
| **Sound Event Detection (SED)** | Temporal IoU $\mathrm{tIoU}([t_s, t_e], [t_s^*, t_e^*])$ | Event-set F1 + strict JSON timestamp schema check | Millisecond boundaries cannot be guessed from text priors, forcing acoustic grounding |
| **Multiple-Choice Audio Reasoning (MMAU/AVQA)** | Exact choice match $\mathbb{I}[\hat{c} = c^*] \in \{0, 1\}$ | `<think>...</think><answer>...</answer>` format score | Apply adaptive length penalties on simple perceptual items to curb bloated CoTs |
| **Zero-Shot Expressive TTS** | Frozen ASR WER + WavLM `SIM-o` + UTMOS / SER | Non-verbal vocalization `NV-CER` (laughs/sighs) & duration outlier penalty | For discrete speech tokens, prefer CosyVoice 3's differentiable **DiffRO** straight-through gradients over black-box rollouts |
| **Full-Duplex Turn Control (DuplexPO)** | Factorized conversational reward `FCDR` over dynamic critical windows | Decouple "when to speak/yield" from "what to say" reward axes | Prevents degenerate always-silent policies or aggressive interruptive policies |

```python
# Minimal temporal grounding + format RLVR plugin skeleton (compatible with ms-swift / verl-omni)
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
    # Penalize overly long text-proxy traces that dilute acoustic attention
    think_match = re.search(r"<think>(.*?)</think>", completion, re.S)
    len_pen = 0.1 if (think_match and len(think_match.group(1)) > 1600) else 0.0
    return 1.0 * tiou + 0.2 * float(fmt_ok) - len_pen
```

---

## 4. Large-Scale Audio Data Engineering: `Emilia-Pipe`, `Lhotse` & `varlen` Packing (`[B-Official Docs & Paper]` / `[C-Isolated GPU Recipe]`)

Scaling pre-training from 1,000 hours (LibriSpeech) to 100k–100M hours (Emilia 101k+ h, YODAS v3 1.1M+ h, MiMo-Audio 100M+ h) overwhelms POSIX inodes and disk IOPS with scattered tiny files. Fixed batch sizes also waste over 60% of GPU FLOPs when 2 s and 30 s clips land in the same batch.

### 4.1 Six-Stage In-the-Wild Cleaning Pipeline: `Emilia-Pipe` & `Emilia2` (`[B-Official Docs & Paper]`)

Open-sourced under Amphion (`open-mmlab/Amphion/tree/main/preprocessors/Emilia`, `arXiv:2407.05361`) and extended by `Emilia2` (`arXiv:2611.13614`), this six-stage pipeline defines the standard recipe for turning raw podcasts and interviews into high-fidelity TTS and speech-LM training data:

1. **Format & loudness standardization**: Decode heterogeneous containers (MP3/M4A/Opus/MP4) to uniform **24 kHz mono WAV** with target loudness normalization.
2. **Source separation (music vs. vocals)**: Strip intro/outro scores, background beds, and transition SFX so generative models do not hallucinate music during silence.
3. **Speaker diarization**: Split multi-speaker conversations into single-speaker segments to keep zero-shot cloning timbre pure.
4. **Fine-grained VAD segmentation**: Cut at natural pauses into **3–30 second** utterances; shorter clips starve prosodic context while longer ones spike attention memory.
5. **Batched ASR & word alignment (`WhisperX`)**: Run VAD-batched transcription with word-level timestamps, automatic language ID, and confidence scores.
6. **Multi-dimensional quality filtering**: Drop clips with abnormal character-to-duration ratios, decoding loops, or **DNSMOS overall scores below 3.0**.

> **Compliance Alert (Data License Contagion)**: While `Emilia-Pipe` code is MIT-licensed, the public pre-processed `amphion/Emilia-Dataset` carries **CC-BY-NC-4.0** non-commercial terms. Popular checkpoints including `F5-TTS`, `Spark-TTS`, and `X-Codec 2.0` inherited non-commercial weight licenses precisely because they trained on Emilia. For commercial models, run `Emilia-Pipe` over your own licensed or CC0/CC-BY audio instead of mixing NC datasets.

### 4.2 `Lhotse` Dynamic Duration Bucketing, `WebDataset` Shards & `varlen` Packing (`[C-Isolated GPU Recipe]`)

Production audio and omni data loaders combine three cooperating layers:

- **Sequential sharded storage (`WebDataset` / `Lhotse Shar`)**: Packs millions of short clips, transcripts, and speaker metadata into contiguous 256 MiB–1 GiB `.tar` shards streamed sequentially from S3/GCS/OSS or local NVMe, eliminating random seek overhead.
- **Duration-aware dynamic bucketing (`Lhotse` `DynamicCutSampler`)**: Groups similar durations and bounds each batch by total seconds (`max_duration`, e.g., 180–300 s) instead of fixed `batch_size`, driving padding below 5% with stateful resumable distributed sharding for preemptible GPUs.
- **Padding-free sequence packing (FlashAttention-2 `varlen` / `cu_seqlens`)**: During Stage 2 long-context multimodal pre-training (8k–32k tokens), concatenates independent audio+text samples end-to-end with cumulative lengths `cu_seqlens` to enforce block-diagonal causal masks with zero cross-sample leakage or pad compute.

```python
# Isolated minimal recipe: Lhotse Shar + DynamicCutSampler + FlashAttention varlen boundaries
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
    # Pack variable-length audio streams into 1D unpadded layout with cu_seqlens for FlashAttention varlen
    seq_lens = [max(1, int(round(c.duration * token_hz))) for c in first_batch]
    cu_seqlens = np.zeros(len(seq_lens) + 1, dtype=np.int32)
    cu_seqlens[1:] = np.cumsum(seq_lens)
    max_seqlen = int(max(seq_lens))
    return len(first_batch), cu_seqlens, max_seqlen
```

---

## 5. Open-Source Speech & Omni Training Frameworks Comparison (`[B-Official Docs & Paper]`)

Beyond `ms-swift` and `verl-omni`, the open-source training landscape splits cleanly between full-stack speech suites (`ESPnet`, `WeNet`, `NeMo`) and rapid research or lightweight fine-tuning toolkits (`SLAM-LLM`, `Amphion`, `LLaMA-Factory`, `Unsloth`). Seven major frameworks are compared below against `SOURCES.lock.json` Cat 4:

| Framework & Official Repo | Core Scope & Representative Models | Data & Distributed Features | License & Commercial Compliance Alerts | Recommended Use Case |
| :--- | :--- | :--- | :--- | :--- |
| **[espnet/espnet](https://github.com/espnet/espnet)** | Academic all-in-one speech suite (ASR, TTS, ST, SE, Codec, **ESPnet-SpeechLM**) | Kaldi-style multi-stage recipes integrated with `Lhotse` and VERSA eval | Code Apache-2.0; corpus and checkpoint licenses vary widely per recipe | Reproducing speech papers, training codecs, and standardized academic baselines |
| **[X-LANCE/SLAM-LLM](https://github.com/X-LANCE/SLAM-LLM)** | Lightweight `Audio Encoder + Projector + LLM` research toolkit (SLAM-ASR / SLAM-Omni) | Modular PyTorch recipes for rapid Whisper/WavLM and projector swaps | Core MIT; **some third-party dataset sub-recipes carry GPL-3.0 notices** | Teaching labs and fast cross-modal projector ablations |
| **[open-mmlab/Amphion](https://github.com/open-mmlab/Amphion)** | Speech/music generation & data preprocessing stack (`DualCodec`, `MaskGCT`, `Vevo`, `Emilia-Pipe`) | Built-in wild-audio cleaning engine plus neural codecs and vocoders | Code MIT; **bundled Emilia weights/data restricted by CC-BY-NC-4.0** | Custom codec R&D, singing conversion, and cleaning proprietary commercial audio |
| **[wenet-e2e/wenet](https://github.com/wenet-e2e/wenet)** | Industrial unified streaming/offline ASR (U2/U2++ DCT Conformer, OSUM multitask speech) | Native WebDataset sharded streaming + production ONNX/C++ export | Code Apache-2.0, commercial-friendly | Enterprise low-latency streaming ASR and custom Chinese/dialect speech models |
| **[NVIDIA/NeMo](https://github.com/NVIDIA/NeMo)** | Enterprise speech & multimodal suite (Parakeet-TDT, Canary, Sortformer) | Deep integration with `Lhotse` Shar, Megatron-Core, and FP8 training | Code Apache-2.0; **Parakeet v2/v3 & Canary v2 are CC-BY-4.0, whereas Sortformer & Canary v1 are CC-BY-NC-4.0** | Industrial ASR training feeding directly into TensorRT-LLM / Triton serving |
| **[hiyouga/LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory)** | Low-barrier YAML-driven fine-tuning (Qwen2-Audio, Qwen2.5-Omni, MiniCPM-o) | Supports LoRA/QLoRA, DPO, PPO, DeepSpeed, and FSDP | Code Apache-2.0; inherits target model and dataset licenses | Teams standardized on YAML pipelines focusing on half-duplex multimodal SFT/DPO |
| **[unslothai/unsloth](https://github.com/unslothai/unsloth)** | Single-GPU memory-optimized LoRA/QLoRA/GRPO (Whisper, Orpheus/CSM TTS, Gemma 3n/4) | Custom Triton kernels delivering up to 2x speedup and 70% VRAM reduction | **Split license**: core `unsloth/*` is Apache-2.0, while **Studio UI & CLI are AGPL-3.0** | Single-GPU fine-tuning of discrete-token TTS and compact multimodal models; keep Studio UI out of proprietary stacks |

---

## 6. Five Anti-Forgetting Strategies & Training Troubleshooting Matrix (`[C-Isolated GPU Recipe]`)

Adapting a strong text LLM to speech or omni modalities exposes three regressions: the "speech tax", catastrophic forgetting, and narrow task overfitting. Combining Chapter 11 principles with the frameworks above, the two tables below map five anti-forgetting mechanisms to concrete config knobs and diagnose seven common multi-GPU training failures.

### 6.1 Concrete Engineering Anchors for Five Anti-Forgetting Mechanisms

| Anti-Forgetting Mechanism | Representative Models & Papers | Implementation in `ms-swift` / `NeMo` / Custom Scripts |
| :--- | :--- | :--- |
| **Frozen Backbone + Modality-Dedicated LoRA (MoLoRA)** | `Phi-4-Multimodal` (`2503.01743`), `Freeze-Omni` (`2411.00774`) | Freeze base LLM weights and allocate separate LoRA adapters and projectors per modality, isolating cross-modal gradient interference |
| **Stage 3 Activation Tuning** | `SALMONN` (`2310.13289`) | When short-task SFT dulls cross-modal reasoning, lower LoRA scaling $\alpha / r$ to generate long responses and fine-tune ~12 steps to restore generalization |
| **Self-Generated Cross-Modal Context Distillation** | `DiVA` (`2410.02678`), `DeSTA2.5-Audio` (`2507.02768`) | Use the frozen text LLM conditioned on transcripts/metadata as a KL teacher to align audio-conditioned outputs with zero distribution drift |
| **High-Ratio Text Replay & Interleaved Pre-Training** | `Moshi` (50% text), `MiMo-Audio` (2.6T text : 2.4T audio) | Maintain 40%–50% pure-text or interleaved text-speech batches during continual full-parameter pre-training to protect math, code, and instruction following |
| **Thinker–Talker Dual-System Decoupling** | `Qwen2.5/3-Omni`, `MiniCPM-o 4.5`, `Gander` | Keep the reasoning backbone predicting only text tokens and high-level hidden states while confining speech-token cross-entropy gradients to a separate Talker |

### 6.2 Multi-GPU Audio & Omni Training Troubleshooting Matrix

| Symptom | Most Likely Root Cause | Diagnostic Action | Recommended Engineering Fix |
| :--- | :--- | :--- | :--- |
| **ZeRO-3 hangs at launch or fails during save** | `ENABLE_AUDIO_OUTPUT=0` omitted on Qwen-Omni; Talker sharded without forward pass | Check logs for `talker` instantiation and `use_submodel_func` routing | Prepend `ENABLE_AUDIO_OUTPUT=0`; alternatively fall back to ZeRO-2 or switch to Megatron `EP` |
| **Sporadic OOMs with sharp step-to-step VRAM spikes** | Uncapped long audio/high-FPS video clips or missing dynamic bucketing/packing | Log max audio seconds and vision tokens per batch | Cap `FPS_MAX_FRAMES` and `VIDEO_MAX_PIXELS`; enable `DynamicCutSampler` or `--packing true` |
| **MoE audio SFT or RL loss diverges suddenly** | Audio tokens collapse onto a few experts, or token-level IS ratio variance explodes | Monitor per-layer expert load entropy and `max_ratio` | Enable `--moe_aux_loss_coeff 1e-3`; switch RL to **GSPO** (`--importance_sampling_level sequence`) |
| **GRPO rewards plateau and gradients vanish** | All $G$ completions in a group pass or fail together, giving $\sigma_r = 0$ (zero-variance collapse) | Track `zero_std_ratio` per step | Increase group size $G \ge 8$, raise sampling temperature, add continuous partial rewards (`tIoU`, `1 - WER`), and filter trivial prompts |
| **Longer audio CoT degrades accuracy** | Inverted scaling: model ignores audio cues and over-reasons on noisy transcripts | Inspect `<think>` traces for explicit acoustic events, pitch, or timestamps | Add **MGRD** acoustically grounded distillation data and apply adaptive thinking-length penalties on simple perceptual items |
| **Fine-tuned model works well, fails commercial legal review** | Training mix pulled in NC corpora/weights such as Emilia, WenetSpeech, or AudioFlamingo | Audit dataset manifest against `SOURCES.lock.json` four-layer matrix | Start from commercially clean Apache-2.0/MIT/CC-BY bases and clean owned or CC0/CC-BY audio with `Emilia-Pipe` |
| **ASR or voice instruction accuracy drops after LoRA merge** | Changed audio encoder downsampling stride, missing `pad_token_id` patch, or insufficient text replay | Evaluate text and audio benchmarks side by side before and after merge | Pin processor package versions (e.g., `qwen_omni_utils>=0.0.9`) and restore 30%–50% pure-text replay |

---

## Further Navigation

- Mathematical principles and full RL derivations: see Chapter 11 and Appendix C `§21.1`.
- Zero-GPU reproduction of GRPO, GSPO, and DiffRO gradients: see [Handbook 05](05_exercises_audio_and_labs.md) exercises `E11-01`–`E11-18` and Lab 5.
- Upstream training framework and license ledger: see [`SOURCES.lock.json`](../SOURCES.lock.json) and [Handbook 06](06_benchmarks_errata_and_licenses.md).
